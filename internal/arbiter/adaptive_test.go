package arbiter

import "testing"

func TestSessionAdapterEndpointAdaptation(t *testing.T) {
	a := NewSessionAdapter(1000, 500, 0.75)

	// Short pause (< 60% of 1000 ms) should not adjust.
	if _, ok := a.OnSpeechResumed(400); ok {
		t.Fatal("unexpected adjustment on short intra-turn pause")
	}

	// Long pause (700 ms >= 600 ms) expands WMaxMs by +200 ms.
	adj, ok := a.OnSpeechResumed(700)
	if !ok || adj.WMaxMs != 1200 {
		t.Fatalf("OnSpeechResumed(700) = (%+v, %v), want WMaxMs=1200", adj, ok)
	}

	// Late continuation expands further by +250 ms.
	adj, ok = a.OnLateContinuation()
	if !ok || adj.WMaxMs != 1450 {
		t.Fatalf("OnLateContinuation = (%+v, %v), want WMaxMs=1450", adj, ok)
	}

	// 3 clean turns relax WMaxMs by -100 ms.
	for i := 0; i < 2; i++ {
		if _, ok := a.OnCleanCommit(); ok {
			t.Fatalf("unexpected relax on clean turn %d", i+1)
		}
	}
	adj, ok = a.OnCleanCommit()
	if !ok || adj.WMaxMs != 1350 {
		t.Fatalf("3rd clean commit = (%+v, %v), want WMaxMs=1350", adj, ok)
	}
}

func TestSessionAdapterBargeAdaptation(t *testing.T) {
	a := NewSessionAdapter(1000, 500, 0.75)

	// Substantive non-backchannel d_long interruptions (e.g. delayed ASR)
	// should not trigger backchannel-threshold tightening.
	if _, ok := a.OnBargeInterrupt("d_long", "Let's talk about diving"); ok {
		t.Fatal("unexpected barge tuning on substantive d_long")
	}
	if _, ok := a.OnBargeInterrupt("d_long", "thirteen meters"); ok {
		t.Fatal("unexpected barge tuning on repeated substantive d_long")
	}

	// First discourse-marker d_long interrupt does not tune yet.
	if _, ok := a.OnBargeInterrupt("d_long", "Yeah."); ok {
		t.Fatal("unexpected barge tuning on first discourse-marker d_long")
	}
	// Second consecutive discourse-marker d_long tightens DLongMs to 250 and
	// BCThreshold to 0.90 (strictly below the 0.93 pure-backchannel ceiling).
	adj, ok := a.OnBargeInterrupt("d_long", "Okay.")
	if !ok || adj.DLongMs != 250 || adj.BCThreshold != 0.90 {
		t.Fatalf("2nd d_long = (%+v, %v), want DLongMs=250 BCThreshold=0.90", adj, ok)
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
