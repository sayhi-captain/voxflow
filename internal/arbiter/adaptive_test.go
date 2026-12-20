package arbiter

import "testing"

func TestSessionAdapterEndpointAdaptation(t *testing.T) {
	a := NewSessionAdapter(1000, 500, 0.75)

	// Short pause (< 60% of 1000 ms) should not adjust.
	if _, ok := a.OnSpeechResumed(400); ok {
		t.Fatal("unexpected adjustment on short intra-turn pause")
	}

	// Long pause (700 ms >= 600 ms) expands WMaxMs proportionally (+15% = +150 ms).
	adj, ok := a.OnSpeechResumed(700)
	if !ok || adj.WMaxMs != 1150 {
		t.Fatalf("OnSpeechResumed(700) = (%+v, %v), want WMaxMs=1150", adj, ok)
	}

	// Late continuation expands further proportionally (+20% = +200 ms).
	adj, ok = a.OnLateContinuation()
	if !ok || adj.WMaxMs != 1350 {
		t.Fatalf("OnLateContinuation = (%+v, %v), want WMaxMs=1350", adj, ok)
	}

	// 3 clean turns relax WMaxMs proportionally (-8% = -80 ms).
	for i := 0; i < 2; i++ {
		if _, ok := a.OnCleanCommit(); ok {
			t.Fatalf("unexpected relax on clean turn %d", i+1)
		}
	}
	adj, ok = a.OnCleanCommit()
	if !ok || adj.WMaxMs != 1270 {
		t.Fatalf("3rd clean commit = (%+v, %v), want WMaxMs=1270", adj, ok)
	}
}

func TestSessionAdapterBargeAdaptation(t *testing.T) {
	a := NewSessionAdapter(1000, 500, 0.75)

	// Non-d_long interruptions (e.g. fast classifier_interrupt) do not tighten DLongMs.
	if _, ok := a.OnBargeInterrupt("classifier_interrupt", "Let's talk about diving"); ok {
		t.Fatal("unexpected barge tuning on fast classifier_interrupt")
	}

	// First d_long interrupt does not tune yet (language-agnostic).
	if _, ok := a.OnBargeInterrupt("d_long", "はい、ちょっと待って"); ok {
		t.Fatal("unexpected barge tuning on first d_long")
	}
	// Second consecutive d_long tightens DLongMs proportionally (55% = 275 ms)
	// and raises BCThreshold (+0.12 = 0.87) regardless of language.
	adj, ok := a.OnBargeInterrupt("d_long", "espera un momento")
	if !ok || adj.DLongMs != 275 || adj.BCThreshold != 0.87 {
		t.Fatalf("2nd d_long = (%+v, %v), want DLongMs=275 BCThreshold=0.87", adj, ok)
	}

	// Two consecutive backchannel resumes restore base thresholds.
	if _, ok := a.OnBargeResume(); ok {
		t.Fatal("unexpected restore on first resume")
	}
	adj, ok = a.OnBargeResume()
	if !ok || adj.DLongMs != 500 || adj.BCThreshold != 0.75 {
		t.Fatalf("2nd resume = (%+v, %v), want base thresholds restored", adj, ok)
	}
}
