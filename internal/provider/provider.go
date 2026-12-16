// Package provider defines the streaming ASR / LLM / TTS seams (design 4.7).
//
// LLM and TTS are callback-style rather than channel-style so that a virtual
// clock run stays single-threaded and deterministic: mock providers schedule
// their output with Clock.AfterFunc, and real providers invoke sink from
// their reader goroutine. Callers must be prepared for sink to run on any
// goroutine, and must not hold locks across Generate/Synthesize.
package provider

import (
	"context"

	"github.com/sayhi-captain/voxflow/internal/state"
)

// ASRResult is a partial or final transcript tagged with its pts range.
type ASRResult struct {
	Text         string
	Final        bool
	StartSamples int64
	EndSamples   int64
}

// StreamingASR is the ASR seam. Finalize forces a vendor flush so a final
// transcript is usually ready by commit (design 4.5 L1).
type StreamingASR interface {
	Push(pcm []byte, ptsSamples int64) error
	Finalize(ctx context.Context) error
	Results() <-chan ASRResult
}

type LLMRequest struct {
	Tags     state.Tags
	UserText string
}

type LLMChunk struct {
	Text  string
	Final bool
}

// LLM streams a reply. Cancelling ctx must stop upstream generation.
type LLM interface {
	Generate(ctx context.Context, req LLMRequest, sink func(LLMChunk)) error
}

type TTSRequest struct {
	Tags state.Tags
	Text string
}

// TTSAudio announces synthesized audio. Phase 0 mocks carry no PCM, only the
// timing facts the kernel needs (first-audio instant and total duration).
type TTSAudio struct {
	First      bool
	Final      bool
	DurationMs int
	PCM        []int16
}

// TTS streams synthesized audio. Cancelling ctx must stop synthesis.
type TTS interface {
	Synthesize(ctx context.Context, req TTSRequest, sink func(TTSAudio)) error
}

// Mode values recorded in the run manifest.
const (
	ModeMock   = "mock"
	ModeLive   = "live"
	ModeReplay = "replay"
)
