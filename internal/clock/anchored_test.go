package clock

import (
	"testing"
	"time"
)

func TestAnchoredFollowsStreamAndInterpolates(t *testing.T) {
	a := NewAnchored()
	// Stream is 10 s "ahead" of wall time (e.g. the client started earlier).
	a.Anchor(10 * SampleRate)
	n1 := a.NowSamples()
	if n1 < 10*SampleRate || n1 > 10*SampleRate+SampleRate/10 {
		t.Fatalf("now = %d, want ~%d", n1, 10*SampleRate)
	}
	time.Sleep(50 * time.Millisecond)
	n2 := a.NowSamples()
	if d := n2 - n1; d < MsToSamples(40) || d > MsToSamples(200) {
		t.Fatalf("interpolated %d samples in ~50 ms", d)
	}
}

func TestAnchoredNeverGoesBackwards(t *testing.T) {
	a := NewAnchored()
	a.Anchor(100000)
	time.Sleep(20 * time.Millisecond)
	hi := a.NowSamples()
	a.Anchor(1000) // stale/late anchor must not rewind the clock
	if lo := a.NowSamples(); lo < hi {
		t.Fatalf("clock moved back: %d < %d", lo, hi)
	}
}

func TestAnchoredTimersAreWallClock(t *testing.T) {
	a := NewAnchored()
	done := make(chan struct{})
	a.AfterFunc(5*time.Millisecond, func() { close(done) })
	select {
	case <-done:
	case <-time.After(2 * time.Second):
		t.Fatal("timer did not fire")
	}
}
