// Package state implements the full-duplex turn state machine transition
// table and the two ID spaces (turn_id / gen_id) from design 4.6.
package state

import (
	"errors"
	"fmt"
)

// Tags scope every async message (design 6.1).
type Tags struct {
	Session  uint32
	CallUUID string
	TurnID   uint64 // user side
	GenID    uint64 // agent side
}

// State is a node in the full-duplex turn state machine.
type State uint8

// Turn state machine states.
const (
	Idle State = iota
	Listening
	EvaluatingEOU
	Thinking // flag: speculative / committed is tracked by the session
	Speaking
	InterruptPending
	Closing
)

var stateNames = [...]string{"Idle", "Listening", "EvaluatingEOU", "Thinking", "Speaking", "InterruptPending", "Closing"}

// String returns the canonical name of s.
func (s State) String() string {
	if int(s) < len(stateNames) {
		return stateNames[s]
	}
	return fmt.Sprintf("State(%d)", s)
}

// Trigger is an input to the machine. Names follow the event column of the
// design 4.6 transition table.
type Trigger uint8

// State machine transition triggers.
const (
	SessionStartedNoGreeting Trigger = iota
	SessionStartedGreeting
	SilenceTrigger    // VADSpeechEnd + silence >= t_trigger
	SpeechResumed     // user speech resumes while evaluating EOU
	PrefetchThreshold // P >= p_prefetch: start speculative generation
	CommitReady       // silence >= W(p) and text ready
	NoSpeechTimeout   // user never spoke within no_speech_timeout
	LateContinuation  // user speech while committed generation has emitted no audio
	FirstTTSFrame     // first TTS frame emitted
	EchoCleanOnset    // echo-clean onset >= onset gate while Speaking
	TTSCompleted      // agent finished speaking
	ResolvedResume    // pending interrupt resolved as backchannel/noise
	ResolvedInterrupt // pending interrupt resolved as interruption (or deadline with speech)
	Hangup            // hangup / fatal error
	numTriggers
)

var triggerNames = [...]string{
	"SessionStartedNoGreeting", "SessionStartedGreeting", "SilenceTrigger", "SpeechResumed",
	"PrefetchThreshold", "CommitReady", "NoSpeechTimeout", "LateContinuation", "FirstTTSFrame",
	"EchoCleanOnset", "TTSCompleted", "ResolvedResume", "ResolvedInterrupt", "Hangup",
}

// String returns the canonical name of t.
func (t Trigger) String() string {
	if int(t) < len(triggerNames) {
		return triggerNames[t]
	}
	return fmt.Sprintf("Trigger(%d)", t)
}

// ErrInvalidTransition is returned for a (state, trigger) pair with no row.
var ErrInvalidTransition = errors.New("state: invalid transition")

type key struct {
	from State
	on   Trigger
}

// table is design section 4.6 verbatim, plus the rows noted below.
//
// Deviations from the written table (flagged for the design owner):
//   - Listening + NoSpeechTimeout -> Thinking. The table lists the timeout
//     only from EvaluatingEOU, but a user who never speaks never leaves
//     Listening (no VADSpeechEnd), so the row would be unreachable.
//   - Thinking + LateContinuation -> Listening. The table says "EvaluatingEOU
//     / Listening"; the user is speaking again, so Listening (same turn_id,
//     reopened) is the consistent target.
var table = map[key]State{
	{Idle, SessionStartedNoGreeting}:      Listening,
	{Idle, SessionStartedGreeting}:        Speaking,
	{Listening, SilenceTrigger}:           EvaluatingEOU,
	{Listening, NoSpeechTimeout}:          Thinking, // deviation, see above
	{EvaluatingEOU, SpeechResumed}:        Listening,
	{EvaluatingEOU, PrefetchThreshold}:    EvaluatingEOU,
	{EvaluatingEOU, CommitReady}:          Thinking,
	{EvaluatingEOU, NoSpeechTimeout}:      Thinking,
	{Thinking, LateContinuation}:          Listening, // deviation, see above
	{Thinking, FirstTTSFrame}:             Speaking,
	{Speaking, EchoCleanOnset}:            InterruptPending,
	{Speaking, TTSCompleted}:              Listening,
	{InterruptPending, ResolvedResume}:    Speaking,
	{InterruptPending, ResolvedInterrupt}: Listening,
	{InterruptPending, TTSCompleted}:      Listening,
}

// Next returns the state reached from `from` on trigger `on`. Hangup is valid
// from every state and is idempotent.
func Next(from State, on Trigger) (State, bool) {
	if on == Hangup {
		return Closing, true
	}
	to, ok := table[key{from, on}]
	return to, ok
}

// Rows returns every explicit (from, trigger, to) row, for tests and docs.
func Rows() [](struct {
	From State
	On   Trigger
	To   State
}) {
	out := make([]struct {
		From State
		On   Trigger
		To   State
	}, 0, len(table))
	for k, v := range table {
		out = append(out, struct {
			From State
			On   Trigger
			To   State
		}{k.from, k.on, v})
	}
	return out
}

// Machine holds the current state.
type Machine struct{ st State }

// State returns the current state.
func (m *Machine) State() State { return m.st }

// Apply performs a transition or returns ErrInvalidTransition (state is left
// unchanged).
func (m *Machine) Apply(on Trigger) (State, error) {
	to, ok := Next(m.st, on)
	if !ok {
		return m.st, fmt.Errorf("%w: %s --%s-->", ErrInvalidTransition, m.st, on)
	}
	m.st = to
	return to, nil
}
