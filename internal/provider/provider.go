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
	"encoding/json"
	"fmt"
	"time"

	"github.com/sayhi-captain/voxflow/internal/state"
)

// HTTPStatusError represents an upstream provider error carrying a structured
// HTTP or protocol status code so callers (such as circuit breakers and
// fallback wrappers) can classify auth/quota failures without fragile substring
// matching on error messages.
type HTTPStatusError struct {
	Provider   string
	StatusCode int
	Message    string
}

func (e *HTTPStatusError) Error() string {
	if e.Message != "" {
		return fmt.Sprintf("%s: status %d: %s", e.Provider, e.StatusCode, e.Message)
	}
	return fmt.Sprintf("%s: status %d", e.Provider, e.StatusCode)
}

// HTTPStatus returns the numeric HTTP/protocol status code.
func (e *HTTPStatusError) HTTPStatus() int { return e.StatusCode }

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

// ToolDef describes a callable function advertised to the LLM.
type ToolDef struct {
	Name        string          `json:"name"`
	Description string          `json:"description,omitempty"`
	Parameters  json.RawMessage `json:"parameters,omitempty"`
	// SideEffect marks state-mutating tools (e.g. booking, refund, payment) so
	// barge-in cancellation preserves an audit record instead of silently
	// pretending the call never happened. Default false = read-only.
	SideEffect bool `json:"-"`
	// TimeoutMs optionally overrides the per-tool execution timeout (0 = session default).
	TimeoutMs int `json:"-"`
}

// ToolCall is a single function invocation requested by the LLM.
type ToolCall struct {
	ID        string `json:"id"`
	Name      string `json:"name"`
	Arguments string `json:"arguments"`
	// IdempotencyKey is a deterministic per-call/turn/round/tool_call_id key
	// populated by the session before execution so downstream side-effecting
	// APIs can safely deduplicate retries.
	IdempotencyKey string `json:"-"`
}

// ToolExecutor runs tool calls requested by the LLM. Implementations must
// honour ctx cancellation so barge-in aborts in-flight calls promptly.
type ToolExecutor interface {
	Execute(ctx context.Context, call ToolCall) (string, error)
}

// Message is one turn of conversation history.
type Message struct {
	Role       string // "user" | "assistant" | "tool"
	Content    string
	ToolCallID string     // set when Role == "tool"
	ToolCalls  []ToolCall // set when Role == "assistant" requested tool calls
}

// LLMRequest carries the prompt, history, and tools for one LLM generation.
type LLMRequest struct {
	Tags     state.Tags
	UserText string
	// System and History are used by real providers; mocks ignore them.
	System  string
	History []Message // includes the current user message as the last entry
	Tools   []ToolDef // optional callable tools advertised to the LLM
}

// LLMChunk is a text delta. Final marks the end of the reply (it may carry
// text too). EndCall requests closing the call after this reply finishes
// playing. ToolCalls carries completed tool invocations when the model
// requests function execution. A non-nil Err ends the stream unsuccessfully.
type LLMChunk struct {
	Text         string
	Final        bool
	EndCall      bool
	Reasoning    bool          // true when hidden reasoning tokens are streaming before content
	ReasoningDur time.Duration // optional reasoning duration observed before content
	ToolCalls    []ToolCall
	Err          error
}

// LLM streams a reply. Cancelling ctx must stop upstream generation.
type LLM interface {
	Generate(ctx context.Context, req LLMRequest, sink func(LLMChunk)) error
}

// TTSRequest carries the text and language metadata for one TTS synthesis.
type TTSRequest struct {
	Tags     state.Tags
	Text     string
	Language string // optional BCP-47 language code (e.g. "en-US", "zh-CN")
}

// WordTimestamp represents a single spoken word's timing span in seconds
// relative to the start of the current TTS generation context.
type WordTimestamp struct {
	Word     string
	StartSec float64
	EndSec   float64
}

// TTSAudio announces synthesized audio. Phase 0 mocks carry no PCM, only the
// timing facts the kernel needs (first-audio instant and total duration).
type TTSAudio struct {
	First          bool
	Final          bool
	DurationMs     int
	PCM            []int16         // 16 kHz mono PCM16 for real providers
	WordTimestamps []WordTimestamp // optional word-level alignment timestamps
	Err            error           // non-nil ends the stream unsuccessfully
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

// TurnRequest carries inputs for an asynchronous EOU probability prediction
// (design 6.2 PredictTurn) dispatched at t_trigger.
type TurnRequest struct {
	Tags               state.Tags
	PCM16              []int16 // optional: last <= 8 s of raw 16 kHz mono user audio
	AgentText          string  // previous agent utterance (text arm)
	UserText           string  // current partial/final user transcript (text arm)
	Language           string
	ASRConfidence      float64 // optional ASR transcript confidence in (0, 1] for dynamic EOU fusion
	TextUnfinalized    bool    // true when UserText still contains an unfinalized streaming ASR partial
	DeadlineMs         uint32
	HasCachedAudioProb bool    // when true, worker reuses CachedAudioProb and runs text EOU only
	CachedAudioProb    float64 // acoustic EOU probability cached from earlier evaluation in the same pause
}

// TurnResult is the outcome of one PredictTurn request.
type TurnResult struct {
	EOUProb      float64 // model-native EOU probability in [0, 1]
	AudioProb    float64 // optional audio-arm probability
	TextProb     float64 // optional text-arm probability
	ModelVersion string
	InferMs      uint32
	AudioInferMs uint32
	TextInferMs  uint32
	QueueMs      uint32
	Err          error
}

// TurnPredictor estimates end-of-turn probability asynchronously at t_trigger.
// Like LLM and TTS it is callback-style so virtual-clock replay runs stay
// single-threaded and deterministic, while live clients invoke sink from their
// RPC goroutine. Callers must not hold locks across PredictTurn.
type TurnPredictor interface {
	PredictTurn(ctx context.Context, req TurnRequest, sink func(TurnResult)) error
}

// BackchannelRequest carries inputs for an asynchronous ClassifyBackchannel
// RPC dispatched to the inference worker during InterruptPending arbitration.
type BackchannelRequest struct {
	Tags             state.Tags
	Text             string    // current partial/final user transcript during overlap
	AgentText        string    // optional agent utterance being spoken
	SpeechMs         uint32    // duration of user overlap speech in milliseconds
	AcousticFeatures []float32 // optional acoustic features (e.g. rms_db, peak_db, zcr)
	Language         string
	DeadlineMs       uint32
}

// BackchannelResult is the outcome of one ClassifyBackchannel request.
type BackchannelResult struct {
	IsBackchannel bool
	Confidence    float64
	IntentLabel   string // e.g. "backchannel", "escape_keyword", "interruption", "noise"
	ModelVersion  string
	InferMs       uint32
	Err           error
}

// BackchannelClassifier distinguishes passive backchannels/noise from real
// user interruptions during InterruptPending arbitration.
type BackchannelClassifier interface {
	ClassifyBackchannel(ctx context.Context, req BackchannelRequest, sink func(BackchannelResult)) error
}

// Mode values recorded in the run manifest.
const (
	ModeMock   = "mock"
	ModeLive   = "live"
	ModeReplay = "replay"
)
