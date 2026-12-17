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
	"time"

	"github.com/sayhi-captain/voxflow/internal/state"
)

// ASRResult is a partial or final transcript tagged with its pts range.
type ASRResult struct {
	Text         string
	Final        bool
	StartSamples int64
	EndSamples   int64
	Confidence   float64 // optional provider confidence [0,1]
	Language     string  // optional detected language (e.g. "en", "zh")
}

// StreamingASR is the ASR seam. Finalize forces a vendor flush so a final
// transcript is usually ready by commit (design 4.5 L1).
type StreamingASR interface {
	Push(pcm []byte, ptsSamples int64) error
	Finalize(ctx context.Context) error
	Results() <-chan ASRResult
}

// Message is one turn of conversation history.
type Message struct {
	Role    string // "user" | "assistant"
	Content string
}

type LLMRequest struct {
	Tags     state.Tags
	UserText string
	// System and History are used by real providers; mocks ignore them.
	System  string
	History []Message // includes the current user message as the last entry
}

// LLMChunk is a text delta. Final marks the end of the reply (it may carry
// text too). EndCall requests closing the call after this reply finishes
// playing. A non-nil Err ends the stream unsuccessfully.
type LLMChunk struct {
	Text         string
	Final        bool
	EndCall      bool
	Reasoning    bool          // true when hidden reasoning tokens are streaming before content
	ReasoningDur time.Duration // optional reasoning duration observed before content
	Err          error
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
	PCM        []int16 // 16 kHz mono PCM16 for real providers
	Err        error   // non-nil ends the stream unsuccessfully
}

// TTS streams synthesized audio. Cancelling ctx must stop synthesis.
type TTS interface {
	Synthesize(ctx context.Context, req TTSRequest, sink func(TTSAudio)) error
}

// TTSInput is the text side of a streaming-input synthesis context. Push
// appends text; last=true closes the context after the text is spoken.
type TTSInput interface {
	Push(text string, last bool) error
}

// StreamingTTS synthesizes speech from text that arrives incrementally (LLM
// deltas flushed by sentence) over one continuing context, so prosody carries
// across chunks. Audio is delivered to sink as 16 kHz mono PCM16. Cancelling
// ctx must stop synthesis and discard queued text.
type StreamingTTS interface {
	Open(ctx context.Context, req TTSRequest, sink func(TTSAudio)) (TTSInput, error)
}

// Mode values recorded in the run manifest.
const (
	ModeMock   = "mock"
	ModeLive   = "live"
	ModeReplay = "replay"
)
