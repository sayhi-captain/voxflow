// Package vad is the in-process fast plane (design 4.2). Phase 0 ships the
// pure-Go energy/zero-crossing fallback model behind the same Engine seam
// that the Silero ONNX model will use in Phase 1.
package vad

import "github.com/sayhi-captain/voxflow/internal/audio"

// Block is one 512-sample (32 ms) block for one session.
type Block struct {
	Session    uint32
	PtsSamples int64
	Samples    []int16
}

// EventKind is the edge produced by a block, if any.
type EventKind uint8

// VAD edge event kinds.
const (
	EventNone EventKind = iota
	EventSpeechStart
	EventSpeechEnd
)

// Result is the per-block outcome. EventTs is the acoustic timestamp: for
// SpeechEnd it is the end of the last speech block, not the decision time
// (PtsSamples+len of the block that triggered it), so latency metrics always
// reference acoustic truth.
type Result struct {
	Session    uint32
	PtsSamples int64
	Prob       float32
	Event      EventKind
	EventTs    int64
	Speaking   bool
	SpeechMs   float64 // populated on EventSpeechEnd
	PeakDB     float64 // peak dBFS across the utterance, populated on EventSpeechEnd
}

// Engine is the tick-batched interface from design 6.1: one block per active
// session per 32 ms tick. The returned slice is owned by the engine and valid
// until the next ProcessTick call. Engines are not safe for concurrent use;
// each shard goroutine owns one.
type Engine interface {
	ProcessTick(batch []Block) []Result
	// Release drops per-session state (hangup).
	Release(session uint32)
}

// Model scores blocks with a speech probability. Implementations may carry
// per-session state (Silero's LSTM); pure-Go implementations must be
// allocation-free per call, and CGO adapters should reuse bounded session pools.
type Model interface {
	Probs(batch []Block, out []float32)
	Release(session uint32)
}

// Config are the hysteresis parameters (design Appendix B).
type Config struct {
	PosThreshold float32
	NegThreshold float32
	MinSilenceMs int
	// MinSpeechMs requires this much consecutive above-threshold audio before
	// SpeechStart is declared (0 = declare on the first block). The event
	// timestamp is still the first block of the run. It keeps clicks and other
	// 1-2 block transients from being reported as the user starting to talk.
	MinSpeechMs int
}

// DefaultConfig matches Appendix B with a 64 ms hangover.
func DefaultConfig() Config {
	return Config{PosThreshold: 0.5, NegThreshold: 0.35, MinSilenceMs: 64}
}

const blockMs = audio.VADBlock * 1000 / audio.SampleRate // 32
