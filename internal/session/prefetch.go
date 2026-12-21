package session

import (
	"context"
	"strings"
	"unicode"

	"github.com/sayhi-captain/voxflow/internal/clock"
	"github.com/sayhi-captain/voxflow/internal/experiment"
	"github.com/sayhi-captain/voxflow/internal/provider"
	"github.com/sayhi-captain/voxflow/internal/state"
)

// prefetchState tracks one in-flight or completed speculative LLM stream.
// All mutable fields are guarded by Session.mu.
type prefetchState struct {
	seq        uint64
	turnID     uint64
	userText   string
	normText   string
	startedAt  int64
	firstTokAt int64
	ctx        context.Context
	cancel     context.CancelFunc

	chunks    []provider.LLMChunk
	done      bool
	err       error
	cancelled bool

	adopted  bool
	flushing bool
	gen      uint64
}

type prefetchDispatch struct {
	llm provider.LLM
	pf  *prefetchState
	req provider.LLMRequest
}

// normalizePrefetchText canonicalizes user transcripts for speculative hit
// matching by stripping punctuation, collapsing whitespace, and lowercasing so
// ASR finalization punctuation updates (e.g. "hello" -> "Hello.") still hit.
func normalizePrefetchText(text string) string {
	var b strings.Builder
	b.Grow(len(text))
	lastSpace := true
	for _, r := range strings.ToLower(strings.TrimSpace(text)) {
		if unicode.IsLetter(r) || unicode.IsNumber(r) {
			b.WriteRune(r)
			lastSpace = false
		} else if !lastSpace {
			b.WriteByte(' ')
			lastSpace = true
		}
	}
	return strings.TrimSpace(b.String())
}

func (s *Session) pPrefetch() float64 {
	if s.d.Cfg.Endpoint.PPrefetch > 0 {
		return s.d.Cfg.Endpoint.PPrefetch
	}
	return experiment.Default().Endpoint.PPrefetch
}

func (s *Session) cancelPrefetchLocked() {
	if s.prefetch == nil {
		return
	}
	pf := s.prefetch
	s.prefetch = nil
	pf.cancelled = true
	pf.chunks = nil
	if pf.cancel != nil {
		pf.cancel()
	}
}

// briefSingleUnitPrefetchThreshold raises the EOU probability bar before
// firing a speculative LLM call on brief single-unit utterances (e.g. "OK.",
// "Yeah.", "嗯") that frequently precede a mid-turn pause and continuation.
const briefSingleUnitPrefetchThreshold = 0.80

// isBriefSingleUnitText reports whether a normalized utterance is a single
// short lexical unit across Latin or CJK/compact scripts.
func isBriefSingleUnitText(norm string) bool {
	if norm == "" || strings.ContainsRune(norm, ' ') {
		return false
	}
	runes := 0
	compact := 0
	for _, r := range norm {
		runes++
		if unicode.Is(unicode.Han, r) || unicode.Is(unicode.Hiragana, r) ||
			unicode.Is(unicode.Katakana, r) || unicode.Is(unicode.Hangul, r) ||
			(r >= 0x0E00 && r <= 0x0E7F) {
			compact++
		}
	}
	if compact > 0 {
		return runes <= 2
	}
	return runes <= 6
}

// minPrefetchAudioProb prevents speculative LLM prefetch when raw acoustic
// prosody strongly indicates the user has not finished speaking.
const minPrefetchAudioProb = 0.40

// maybePreparePrefetchLocked starts a side-effect-free speculative LLM stream
// when EnablePrefetch is true and eouProb >= PPrefetch during EvaluatingEOU.
// Speculative prefetch is skipped when Tools are configured so committed turns
// never silently adopt a tool-less stream.
func (s *Session) maybePreparePrefetchLocked(eouProb, audioProb float64) (prefetchDispatch, bool) {
	if !s.d.EnablePrefetch || s.d.LLM == nil || len(s.d.Tools) > 0 || s.m.State() != state.EvaluatingEOU {
		return prefetchDispatch{}, false
	}
	if audioProb > 0 && audioProb < minPrefetchAudioProb {
		return prefetchDispatch{}, false
	}
	userText := s.peekUserTextLocked()
	norm := normalizePrefetchText(userText)
	if norm == "" {
		return prefetchDispatch{}, false
	}
	isBrief := isBriefSingleUnitText(norm)
	if s.interim != "" && isBrief {
		// Wait for ASR finalization on brief unfinalized partials (e.g. "Okay.",
		// "Right.", "好的") so trailing words are not raced by an early LLM start.
		return prefetchDispatch{}, false
	}
	minProb := s.pPrefetch()
	if isBrief && minProb < briefSingleUnitPrefetchThreshold {
		minProb = briefSingleUnitPrefetchThreshold
	}
	if eouProb < minProb {
		return prefetchDispatch{}, false
	}
	turn := s.id.Turn()
	if s.prefetch != nil && !s.prefetch.cancelled && s.prefetch.err == nil &&
		s.prefetch.turnID == turn && s.prefetch.normText == norm {
		// Already prefetching this exact normalized utterance.
		return prefetchDispatch{}, false
	}
	s.cancelPrefetchLocked()
	s.prefetchSeq++
	ctx, cancel := context.WithCancel(context.Background())
	pf := &prefetchState{
		seq:       s.prefetchSeq,
		turnID:    turn,
		userText:  userText,
		normText:  norm,
		startedAt: s.now(),
		ctx:       ctx,
		cancel:    cancel,
	}
	s.prefetch = pf
	req := s.buildLLMRequestLocked(turn, 0, userText, true, false)
	return prefetchDispatch{
		llm: s.d.LLM,
		pf:  pf,
		req: req,
	}, true
}

func (s *Session) dispatchPrefetch(d prefetchDispatch) {
	if d.llm == nil || d.pf == nil {
		return
	}
	sink := func(c provider.LLMChunk) { s.onPrefetchChunk(d.pf, c) }
	if err := d.llm.Generate(d.pf.ctx, d.req, sink); err != nil {
		sink(provider.LLMChunk{Err: err})
	}
}

func (s *Session) onPrefetchChunk(pf *prefetchState, c provider.LLMChunk) {
	s.mu.Lock()
	if s.closed || pf.cancelled {
		s.mu.Unlock()
		return
	}
	if !pf.adopted {
		if c.Err != nil {
			pf.err = c.Err
			pf.done = true
			s.mu.Unlock()
			return
		}
		if pf.firstTokAt == 0 && !c.Reasoning && c.Text != "" {
			pf.firstTokAt = s.now()
		}
		pf.chunks = append(pf.chunks, c)
		if c.Final {
			pf.done = true
		}
		s.mu.Unlock()
		return
	}
	// Adopted by a committed generation.
	if pf.flushing {
		// Preserve strict FIFO ordering while drainPrefetch is replaying buffered chunks.
		pf.chunks = append(pf.chunks, c)
		s.mu.Unlock()
		return
	}
	gen := pf.gen
	s.mu.Unlock()
	s.onLLM(gen, c)
}

// tryAdoptPrefetchLocked checks whether the active speculative stream matches
// the committed userText. On hit it transfers ownership to gen and returns the
// prefetchState for immediate draining after s.mu is released.
func (s *Session) tryAdoptPrefetchLocked(userText string, gen uint64, now int64) (*prefetchState, float64) {
	pf := s.prefetch
	if pf == nil {
		return nil, 0
	}
	norm := normalizePrefetchText(userText)
	if pf.cancelled || pf.err != nil || len(s.d.Tools) > 0 || pf.turnID != s.id.Turn() || norm == "" || pf.normText != norm {
		s.cancelPrefetchLocked()
		return nil, 0
	}
	s.prefetch = nil
	pf.adopted = true
	pf.flushing = true
	pf.gen = gen
	savedSamples := now - pf.startedAt
	if savedSamples < 0 {
		savedSamples = 0
	}
	return pf, clock.SamplesToMs(savedSamples)
}

// drainPrefetch flushes all buffered speculative chunks into s.onLLM in strict
// FIFO order, seamlessly handing off to live streaming once the buffer is empty.
func (s *Session) drainPrefetch(pf *prefetchState) {
	if pf == nil {
		return
	}
	for {
		s.mu.Lock()
		if s.closed || pf.cancelled || !s.id.AcceptAgent(pf.gen) {
			pf.flushing = false
			pf.chunks = nil
			s.mu.Unlock()
			return
		}
		if len(pf.chunks) == 0 {
			pf.flushing = false
			s.mu.Unlock()
			return
		}
		batch := pf.chunks
		pf.chunks = nil
		gen := pf.gen
		s.mu.Unlock()

		for _, ch := range batch {
			s.onLLM(gen, ch)
		}
	}
}
