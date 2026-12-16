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

func NewNullASR() *NullASR { return &NullASR{ch: make(chan ASRResult)} }

func (*NullASR) Push([]byte, int64) error       { return nil }
func (*NullASR) Finalize(context.Context) error { return nil }
func (n *NullASR) Results() <-chan ASRResult    { return n.ch }
