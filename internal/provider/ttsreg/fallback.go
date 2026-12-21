package ttsreg

import (
	"context"
	"errors"
	"log/slog"
	"strings"
	"sync"
	"time"

	"github.com/sayhi-captain/voxflow/internal/provider"
)

const (
	transientCooldown = 30 * time.Second
	permanentCooldown = 5 * time.Minute
)

// FallbackSynth wraps a primary TTS Synth with a secondary fallback Synth.
// When the primary fails during Warm, Open, Push, or before emitting its first
// audio frame, FallbackSynth trips a circuit breaker for the primary and
// transparently serves the turn (and subsequent turns during cooldown) from
// the fallback synthesizer.
type FallbackSynth struct {
	primaryName  string
	primaryCap   string
	primary      Synth
	fallbackName string
	fallbackCap  string
	fallback     Synth
	log          *slog.Logger
	now          func() time.Time

	mu                  sync.Mutex
	primaryDegradedTill time.Time
}

var _ Synth = (*FallbackSynth)(nil)

// NewFallback returns a Synth that fails over from primary to fallback.
func NewFallback(primaryName string, primary Synth, fallbackName string, fallback Synth, log *slog.Logger) *FallbackSynth {
	return &FallbackSynth{
		primaryName:  primaryName,
		primaryCap:   primaryName,
		primary:      primary,
		fallbackName: fallbackName,
		fallbackCap:  fallbackName,
		fallback:     fallback,
		log:          log,
		now:          time.Now,
	}
}

// WithCaps sets the provider/model capability labels reported by ActiveCap.
func (f *FallbackSynth) WithCaps(primaryCap, fallbackCap string) *FallbackSynth {
	if primaryCap != "" {
		f.primaryCap = primaryCap
	}
	if fallbackCap != "" {
		f.fallbackCap = fallbackCap
	}
	return f
}

// ActiveCap returns the currently active TTS capability label (primary or
// fallback when primary is in cooldown).
func (f *FallbackSynth) ActiveCap() string {
	if f.primaryDegraded() {
		return f.fallbackCap
	}
	return f.primaryCap
}

func isPermanentTTSError(err error) bool {
	if err == nil {
		return false
	}
	msg := strings.ToLower(err.Error())
	for _, tok := range []string{
		"401", "402", "403",
		"payment required",
		"quota_exceeded",
		"credits limit",
		"unauthorized",
		"forbidden",
		"invalid api key",
	} {
		if strings.Contains(msg, tok) {
			return true
		}
	}
	return false
}

func (f *FallbackSynth) primaryDegraded() bool {
	f.mu.Lock()
	defer f.mu.Unlock()
	return !f.primaryDegradedTill.IsZero() && f.now().Before(f.primaryDegradedTill)
}

func (f *FallbackSynth) tripPrimary(stage string, err error) {
	cooldown := transientCooldown
	if isPermanentTTSError(err) {
		cooldown = permanentCooldown
	}
	f.mu.Lock()
	alreadyTripped := !f.primaryDegradedTill.IsZero() && f.now().Before(f.primaryDegradedTill)
	f.primaryDegradedTill = f.now().Add(cooldown)
	f.mu.Unlock()

	if f.log != nil && !alreadyTripped {
		f.log.LogAttrs(context.Background(), slog.LevelWarn, "tts_fallback_activated",
			slog.String("primary", f.primaryName),
			slog.String("fallback", f.fallbackName),
			slog.String("stage", stage),
			slog.Int64("cooldown_sec", int64(cooldown.Seconds())),
			slog.String("err", err.Error()),
		)
	}
}

func warmIfSupported(ctx context.Context, s Synth) error {
	if w, ok := s.(interface{ Warm(context.Context) error }); ok {
		return w.Warm(ctx)
	}
	return nil
}

// Warm pre-warms the primary synthesizer, failing over to the fallback if
// primary warmup fails (e.g. 402 quota exceeded or network error).
func (f *FallbackSynth) Warm(ctx context.Context) error {
	if f.primaryDegraded() {
		return warmIfSupported(ctx, f.fallback)
	}
	if err := warmIfSupported(ctx, f.primary); err != nil {
		if ctx.Err() != nil {
			return err
		}
		f.tripPrimary("warm", err)
		return warmIfSupported(ctx, f.fallback)
	}
	return nil
}

// Open starts a TTS generation on the primary synthesizer (or directly on the
// fallback while primary is in cooldown). If primary fails on Open or before
// emitting any audio, the turn seamlessly fails over to the fallback.
func (f *FallbackSynth) Open(ctx context.Context, req provider.TTSRequest, sink func(provider.TTSAudio)) (provider.TTSInput, error) {
	if f.primaryDegraded() {
		return f.fallback.Open(ctx, req, sink)
	}

	fi := &fallbackInput{
		f:    f,
		ctx:  ctx,
		req:  req,
		sink: sink,
	}

	in, err := f.primary.Open(ctx, req, fi.onPrimaryAudio)
	if err != nil {
		if ctx.Err() != nil {
			return nil, err
		}
		f.tripPrimary("open", err)
		return f.fallback.Open(ctx, req, sink)
	}

	fi.mu.Lock()
	if fi.switched {
		// onPrimaryAudio already failed over before Open returned.
		fb := fi.active
		fi.mu.Unlock()
		if fb == nil {
			return nil, errors.New("tts fallback failed")
		}
		return fi, nil
	}
	fi.active = in
	fi.mu.Unlock()
	return fi, nil
}

// Close closes both primary and fallback synthesizers.
func (f *FallbackSynth) Close() error {
	var errs []error
	if f.primary != nil {
		if err := f.primary.Close(); err != nil {
			errs = append(errs, err)
		}
	}
	if f.fallback != nil {
		if err := f.fallback.Close(); err != nil {
			errs = append(errs, err)
		}
	}
	return errors.Join(errs...)
}

type queuedChunk struct {
	text string
	last bool
}

type fallbackInput struct {
	f    *FallbackSynth
	ctx  context.Context
	req  provider.TTSRequest
	sink func(provider.TTSAudio)

	mu        sync.Mutex
	active    provider.TTSInput
	switched  bool
	audioSeen bool
	chunks    []queuedChunk
}

func (fi *fallbackInput) Push(text string, last bool) error {
	fi.mu.Lock()
	if !fi.audioSeen && !fi.switched {
		fi.chunks = append(fi.chunks, queuedChunk{text: text, last: last})
	}
	active := fi.active
	switched := fi.switched
	audioSeen := fi.audioSeen
	fi.mu.Unlock()

	if active == nil {
		return errors.New("tts: input not open")
	}
	err := active.Push(text, last)
	if err == nil || switched || audioSeen || fi.ctx.Err() != nil {
		return err
	}
	// Primary Push failed before any audio was emitted: switch to fallback and
	// replay all buffered chunks (including the one that just failed).
	return fi.failover("push", err)
}

func (fi *fallbackInput) onPrimaryAudio(a provider.TTSAudio) {
	fi.mu.Lock()
	if fi.switched {
		fi.mu.Unlock()
		return
	}
	if a.Err != nil {
		audioSeen := fi.audioSeen
		fi.mu.Unlock()
		if !audioSeen && fi.ctx.Err() == nil {
			if err := fi.failover("stream", a.Err); err == nil {
				return
			}
		} else if fi.ctx.Err() == nil {
			fi.f.tripPrimary("stream", a.Err)
		}
		fi.sink(a)
		return
	}
	if len(a.PCM) > 0 {
		fi.audioSeen = true
		fi.chunks = nil // no longer needed once audio flows
	}
	fi.mu.Unlock()
	fi.sink(a)
}

func (fi *fallbackInput) failover(stage string, primaryErr error) error {
	fi.mu.Lock()
	if fi.switched || fi.audioSeen {
		fi.mu.Unlock()
		return primaryErr
	}
	fi.switched = true
	replay := append([]queuedChunk(nil), fi.chunks...)
	fi.chunks = nil
	fi.mu.Unlock()

	fi.f.tripPrimary(stage, primaryErr)
	fbIn, err := fi.f.fallback.Open(fi.ctx, fi.req, fi.sink)
	if err != nil {
		return err
	}

	fi.mu.Lock()
	fi.active = fbIn
	fi.mu.Unlock()

	for _, ch := range replay {
		if err := fbIn.Push(ch.text, ch.last); err != nil {
			return err
		}
	}
	return nil
}
