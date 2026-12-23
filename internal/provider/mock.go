package provider

import (
	"context"
	"time"

	"github.com/sayhi-captain/voxflow/internal/clock"
)

// MockLLM replies with a fixed text after a fixed first-chunk latency on the
// injected Clock, so runs are deterministic under a virtual clock.
type MockLLM struct {
	Clock        clock.Clock
	FirstChunkIn time.Duration
	Reply        string
}

// Generate implements LLM.
func (m *MockLLM) Generate(ctx context.Context, _ LLMRequest, sink func(LLMChunk)) error {
	t := m.Clock.AfterFunc(m.FirstChunkIn, func() {
		if ctx.Err() == nil {
			sink(LLMChunk{Text: m.Reply, Final: true})
		}
	})
	context.AfterFunc(ctx, func() { t.Stop() })
	return nil
}

// MockTTS emits one chunk carrying the first-audio instant and the reply's
// playout duration, after a fixed TTFB.
type MockTTS struct {
	Clock      clock.Clock
	TTFB       time.Duration
	ReplyDurMs int
}

// Synthesize implements TTS.
func (m *MockTTS) Synthesize(ctx context.Context, _ TTSRequest, sink func(TTSAudio)) error {
	t := m.Clock.AfterFunc(m.TTFB, func() {
		if ctx.Err() == nil {
			sink(TTSAudio{First: true, Final: true, DurationMs: m.ReplyDurMs})
		}
	})
	context.AfterFunc(ctx, func() { t.Stop() })
	return nil
}

// NullASR is the Phase-0 ASR: no transcripts, Finalize is a no-op. With it
// S2 (text ready) is 0 by construction.
type NullASR struct{ ch chan ASRResult }

// NewNullASR returns a NullASR instance.
func NewNullASR() *NullASR { return &NullASR{ch: make(chan ASRResult)} }

// Push implements StreamingASR.
func (*NullASR) Push([]byte, int64) error { return nil }

// Finalize implements StreamingASR.
func (*NullASR) Finalize(context.Context) error { return nil }

// Results implements StreamingASR.
func (n *NullASR) Results() <-chan ASRResult { return n.ch }

// MockTurnPredictor returns a deterministic EOU probability after Latency on
// the injected Clock (used by virtual-clock tests and offline replay).
type MockTurnPredictor struct {
	Clock   clock.Clock
	Latency time.Duration
	// Fn, if non-nil, computes the TurnResult for each request; otherwise Prob
	// is returned with ModelVersion "mock".
	Fn   func(TurnRequest) TurnResult
	Prob float64
}

// PredictTurn implements TurnPredictor.
func (m *MockTurnPredictor) PredictTurn(ctx context.Context, req TurnRequest, sink func(TurnResult)) error {
	t := m.Clock.AfterFunc(m.Latency, func() {
		if ctx.Err() != nil {
			return
		}
		var res TurnResult
		if m.Fn != nil {
			res = m.Fn(req)
		} else {
			res = TurnResult{
				EOUProb:      m.Prob,
				ModelVersion: "mock",
				InferMs:      uint32(m.Latency.Milliseconds()),
			}
		}
		sink(res)
	})
	context.AfterFunc(ctx, func() { t.Stop() })
	return nil
}
