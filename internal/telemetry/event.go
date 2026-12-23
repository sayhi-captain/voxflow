// Package telemetry holds the control-plane event schema (design 6.3), the
// timeline recorder, run manifest and small statistics helpers.
package telemetry

// EventType names a low-frequency control-plane event. Never per-frame audio.
type EventType string

// Control-plane timeline event types.
const (
	SessionStarted       EventType = "SessionStarted" // carries the run manifest
	VADSpeechStart       EventType = "VADSpeechStart"
	VADSpeechEnd         EventType = "VADSpeechEnd"
	ASRPartial           EventType = "ASRPartial"
	ASRFinal             EventType = "ASRFinal"
	TurnEvaluated        EventType = "TurnEvaluated"
	SpeculationStarted   EventType = "SpeculationStarted"
	SpeculationCancelled EventType = "SpeculationCancelled"
	SpeculationPromoted  EventType = "SpeculationPromoted"
	IntentMatched        EventType = "IntentMatched"
	InterruptPending     EventType = "InterruptPending"
	BackchannelFiltered  EventType = "BackchannelFiltered"
	EchoSuspected        EventType = "EchoSuspected"
	UserInterrupted      EventType = "UserInterrupted"
	LLMFirstToken        EventType = "LLMFirstToken"
	TTSRequestSent       EventType = "TTSRequestSent"
	TTSFirstAudio        EventType = "TTSFirstAudio"
	TTSCancelled         EventType = "TTSCancelled"
	TTSCompleted         EventType = "TTSCompleted"
	PlayoutAck           EventType = "PlayoutAck"
	StaleDropped         EventType = "StaleDropped"
	AudioDropped         EventType = "AudioDropped"
	VADLag               EventType = "VADLag"
	InferenceDegraded    EventType = "InferenceDegraded"
	UserSilenceTimeout   EventType = "UserSilenceTimeout"
	SessionEnded         EventType = "SessionEnded"

	// TurnCommitted is an addition to the design 6.3 list: the metric
	// definitions in 7.3 (excess_wait uses commit_ts) need the EOU commit
	// instant as its own event rather than inferring it from first audio.
	TurnCommitted EventType = "TurnCommitted"

	// ToolCallStarted records dispatch of a single LLM tool invocation.
	ToolCallStarted EventType = "ToolCallStarted"
)

// Event is one timeline entry. TsSamples is the sample-clock timestamp
// (acoustic truth for VAD events, event time otherwise).
type Event struct {
	Type      EventType      `json:"type"`
	Session   uint32         `json:"session"`
	TsSamples int64          `json:"ts_samples"`
	TurnID    uint64         `json:"turn_id"`
	GenID     uint64         `json:"gen_id"`
	LatencyMs float64        `json:"latency_ms,omitempty"`
	Payload   map[string]any `json:"payload,omitempty"`
}

// Recorder receives events. Implementations must be safe for concurrent use.
type Recorder interface {
	Emit(Event)
}

// Discard drops every event.
type Discard struct{}

// Emit implements Recorder.
func (Discard) Emit(Event) {}
