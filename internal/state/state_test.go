package state

import (
	"errors"
	"testing"
)

// The expected rows are written out independently of the production table so
// that an accidental edit to either is caught.
var wantRows = []struct {
	from State
	on   Trigger
	to   State
}{
	{Idle, SessionStartedNoGreeting, Listening},
	{Idle, SessionStartedGreeting, Speaking},
	{Listening, SilenceTrigger, EvaluatingEOU},
	{Listening, NoSpeechTimeout, Thinking},
	{EvaluatingEOU, SpeechResumed, Listening},
	{EvaluatingEOU, PrefetchThreshold, EvaluatingEOU},
	{EvaluatingEOU, CommitReady, Thinking},
	{EvaluatingEOU, NoSpeechTimeout, Thinking},
	{Thinking, LateContinuation, Listening},
	{Thinking, FirstTTSFrame, Speaking},
	{Speaking, EchoCleanOnset, InterruptPending},
	{Speaking, TTSCompleted, Listening},
	{InterruptPending, ResolvedResume, Speaking},
	{InterruptPending, ResolvedInterrupt, Listening},
	{InterruptPending, TTSCompleted, Listening},
}

func TestTransitionTable(t *testing.T) {
	if got, want := len(Rows()), len(wantRows); got != want {
		t.Fatalf("table has %d rows, want %d", got, want)
	}
	valid := map[key]bool{}
	for _, r := range wantRows {
		valid[key{r.from, r.on}] = true
		got, ok := Next(r.from, r.on)
		if !ok || got != r.to {
			t.Errorf("%s --%s--> %s: got %s ok=%v", r.from, r.on, r.to, got, ok)
		}
	}
	// Every other (state, trigger) pair other than Hangup must be rejected.
	for s := Idle; s <= Closing; s++ {
		for tr := Trigger(0); tr < numTriggers; tr++ {
			if tr == Hangup || valid[key{s, tr}] {
				continue
			}
			if to, ok := Next(s, tr); ok {
				t.Errorf("%s --%s--> %s should be invalid", s, tr, to)
			}
		}
	}
}

func TestHangupFromAnyStateIsIdempotent(t *testing.T) {
	for s := Idle; s <= Closing; s++ {
		m := Machine{st: s}
		for i := 0; i < 2; i++ {
			if got, err := m.Apply(Hangup); err != nil || got != Closing {
				t.Fatalf("from %s: got %s err=%v", s, got, err)
			}
		}
	}
}

func TestMachineRejectsAndKeepsState(t *testing.T) {
	m := Machine{st: Listening}
	_, err := m.Apply(FirstTTSFrame)
	if !errors.Is(err, ErrInvalidTransition) || m.State() != Listening {
		t.Fatalf("err=%v state=%s", err, m.State())
	}
}

func TestHappyPath(t *testing.T) {
	var m Machine
	for _, tr := range []Trigger{SessionStartedNoGreeting, SilenceTrigger, CommitReady, FirstTTSFrame, TTSCompleted} {
		if _, err := m.Apply(tr); err != nil {
			t.Fatal(err)
		}
	}
	if m.State() != Listening {
		t.Fatalf("end state %s", m.State())
	}
}

func TestCancellingSpeculationLeavesTurnAlone(t *testing.T) {
	var ids IDs
	turn := ids.NextTurn()
	spec := ids.StartGen(true)
	if !ids.AcceptAgent(spec) {
		t.Fatal("in-flight speculative gen must be accepted")
	}
	ids.CancelGen(spec)
	if ids.Turn() != turn {
		t.Fatal("turn_id changed when cancelling a speculative gen")
	}
	if !ids.AcceptUser(turn) {
		t.Fatal("ASR for the continuing user turn must still be accepted")
	}
	if ids.AcceptAgent(spec) || ids.StaleAgent != 1 {
		t.Fatalf("cancelled gen accepted or not counted (stale=%d)", ids.StaleAgent)
	}
}

func TestPromoteAndStaleUser(t *testing.T) {
	var ids IDs
	turn := ids.NextTurn()
	spec := ids.StartGen(true)
	if !ids.Promote() || ids.Live() != spec || ids.Spec() != 0 {
		t.Fatalf("promote failed: live=%d spec=%d", ids.Live(), ids.Spec())
	}
	if ids.Promote() {
		t.Fatal("second promote should fail")
	}
	ids.NextTurn()
	if ids.AcceptUser(turn) || ids.StaleUser != 1 {
		t.Fatal("result from a closed turn must be dropped and counted")
	}
}

func TestCommittedGenReplacesLive(t *testing.T) {
	var ids IDs
	ids.NextTurn()
	g1 := ids.StartGen(false)
	g2 := ids.StartGen(false)
	if ids.AcceptAgent(g1) || !ids.AcceptAgent(g2) {
		t.Fatal("only the newest committed generation is live")
	}
	if ids.AcceptAgent(0) {
		t.Fatal("gen 0 is never valid")
	}
}
