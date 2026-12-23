package ttsreg

import (
	"context"
	"errors"
	"log/slog"
	"sync"
	"time"

	"github.com/sayhi-captain/voxflow/internal/provider"
)

const (
	transientCooldown = provider.DefaultTransientCooldown
	permanentCooldown = provider.DefaultPermanentCooldown
)

// isPermanentTTSError delegates to the shared third-party permanent error detector.
var isPermanentTTSError = provider.IsPermanentError

// FallbackSynth wraps a primary TTS Synth with an optional secondary fallback
// Synth backed by the shared provider.CircuitBreaker. When fallback is nil, all
// calls pass straight through to primary.
type FallbackSynth struct {
	primary  Synth
	fallback Synth
	cb       *provider.CircuitBreaker
	now      func() time.Time
}

var _ Synth = (*FallbackSynth)(nil)

// NewFallback returns a Synth that fails over from primary to fallback.
// fallback may be nil when no backup TTS provider is configured.
func NewFallback(primaryName string, primary Synth, fallbackName string, fallback Synth, log *slog.Logger) *FallbackSynth {
	f := &FallbackSynth{
		primary:  primary,
		fallback: fallback,
		now:      time.Now,
	}
	f.cb = provider.NewCircuitBreaker(provider.CircuitBreakerConfig{
		Component:    "tts",
		PrimaryName:  primaryName,
		FallbackName: fallbackName,
		Log:          log,
		Now: func() time.Time {
			if f.now != nil {
				return f.now()
			}
			return time.Now()
		},
	})
	return f
}

// WithCaps sets the provider/model capability labels reported by ActiveCap.
func (f *FallbackSynth) WithCaps(primaryCap, fallbackCap string) *FallbackSynth {
	f.cb.SetCaps(primaryCap, fallbackCap)
	return f
}

// WithCooldowns overrides the transient and permanent primary cooldown windows.
// Non-positive values keep the existing cooldown.
func (f *FallbackSynth) WithCooldowns(transient, permanent time.Duration) *FallbackSynth {
	f.cb.SetCooldowns(transient, permanent)
	return f
}

// HasFallback reports whether a secondary TTS synthesizer is configured.
func (f *FallbackSynth) HasFallback() bool { return f.fallback != nil }

// ActiveCap returns the currently active TTS capability label. Once tripped,
// it continues reporting fallbackCap through both open cooldown and half-open
// probe states until the primary actually succeeds again.
func (f *FallbackSynth) ActiveCap() string {
	var pLive, fbLive string
	if ac, ok := f.primary.(interface{ ActiveCap() string }); ok {
		pLive = ac.ActiveCap()
	}
	if f.fallback != nil {
		if ac, ok := f.fallback.(interface{ ActiveCap() string }); ok {
			fbLive = ac.ActiveCap()
		}
	}
	return f.cb.ActiveCap(pLive, fbLive)
}

func warmIfSupported(ctx context.Context, s Synth) error {
	if s == nil {
		return nil
	}
	if w, ok := s.(interface{ Warm(context.Context) error }); ok {
		return w.Warm(ctx)
	}
	return nil
}

func warmLangsIfSupported(ctx context.Context, s Synth, langs []string) error {
	if s == nil {
		return nil
	}
	if len(langs) > 0 {
		if wl, ok := s.(interface {
			WarmLanguages(context.Context, []string) error
		}); ok {
			return wl.WarmLanguages(ctx, langs)
		}
	}
	return warmIfSupported(ctx, s)
}

// Warm pre-warms the primary synthesizer, failing over to the fallback if
// primary warmup fails (e.g. 402 quota exceeded or network error).
func (f *FallbackSynth) Warm(ctx context.Context) error {
	return f.WarmLanguages(ctx, nil)
}

// WarmLanguages pre-warms the primary synthesizer for langs (falling back to
// single-pool Warm when unsupported), failing over to the fallback on error.
func (f *FallbackSynth) WarmLanguages(ctx context.Context, langs []string) error {
	if f.fallback == nil {
		return warmLangsIfSupported(ctx, f.primary, langs)
	}
	if f.cb.PrimaryDegraded() {
		return warmLangsIfSupported(ctx, f.fallback, langs)
	}
	if err := warmLangsIfSupported(ctx, f.primary, langs); err != nil {
		if ctx.Err() != nil {
			return err
		}
		f.cb.Trip(ctx, "warm", err)
		return warmLangsIfSupported(ctx, f.fallback, langs)
	}
	f.cb.MarkPrimaryHealthy(ctx)
	return nil
}

// Open starts a TTS generation on the primary synthesizer (or directly on the
// fallback while primary is in cooldown). If primary fails on Open or before
// emitting any audio, the turn seamlessly fails over to the fallback.
func (f *FallbackSynth) Open(ctx context.Context, req provider.TTSRequest, sink func(provider.TTSAudio)) (provider.TTSInput, error) {
	if f.fallback == nil {
		return f.primary.Open(ctx, req, sink)
	}
	if f.cb.PrimaryDegraded() {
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
		f.cb.Trip(ctx, "open", err)
		return f.fallback.Open(ctx, req, sink)
	}

	fi.mu.Lock()
	if fi.switched {
		done := fi.failoverDone
		fb := fi.active
		fbErr := fi.failoverErr
		fi.mu.Unlock()
		if done != nil {
			select {
			case <-done:
			case <-ctx.Done():
				return nil, ctx.Err()
			}
			fi.mu.Lock()
			fb = fi.active
			fbErr = fi.failoverErr
			fi.mu.Unlock()
		}
		if fb == nil {
			if fbErr != nil {
				return nil, fbErr
			}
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

	mu           sync.Mutex
	active       provider.TTSInput
	switched     bool
	failoverDone chan struct{}
	failoverErr  error
	audioSeen    bool
	chunks       []queuedChunk
}

func (fi *fallbackInput) Push(text string, last bool) error {
	fi.mu.Lock()
	if !fi.audioSeen && !fi.switched {
		fi.chunks = append(fi.chunks, queuedChunk{text: text, last: last})
	}
	active := fi.active
	switched := fi.switched
	audioSeen := fi.audioSeen
	done := fi.failoverDone
	fi.mu.Unlock()

	if active == nil && switched && done != nil {
		select {
		case <-done:
		case <-fi.ctx.Done():
			return fi.ctx.Err()
		}
		fi.mu.Lock()
		active = fi.active
		fi.mu.Unlock()
	}
	if active == nil {
		return errors.New("tts: input not open")
	}
	err := active.Push(text, last)
	if err == nil || switched || audioSeen || fi.ctx.Err() != nil {
		return err
	}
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
			fi.f.cb.Trip(fi.ctx, "stream", a.Err)
		}
		fi.sink(a)
		return
	}
	if len(a.PCM) > 0 {
		firstAudio := !fi.audioSeen
		fi.audioSeen = true
		fi.chunks = nil
		fi.mu.Unlock()
		if firstAudio {
			fi.f.cb.MarkPrimaryHealthy(fi.ctx)
		}
		fi.sink(a)
		return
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
	done := make(chan struct{})
	fi.failoverDone = done
	replay := append([]queuedChunk(nil), fi.chunks...)
	fi.chunks = nil
	fi.mu.Unlock()

	defer close(done)

	fi.f.cb.Trip(fi.ctx, stage, primaryErr)
	fbIn, err := fi.f.fallback.Open(fi.ctx, fi.req, fi.sink)
	if err != nil {
		fi.mu.Lock()
		fi.failoverErr = err
		fi.mu.Unlock()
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
