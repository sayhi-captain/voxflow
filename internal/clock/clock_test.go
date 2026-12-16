package clock

import (
	"reflect"
	"testing"
	"time"
)

func TestSampleConversionsExact(t *testing.T) {
	if got := SamplesToDuration(512); got != 32*time.Millisecond {
		t.Fatalf("512 samples = %v, want 32ms", got)
	}
	if got := DurationToSamples(32 * time.Millisecond); got != 512 {
		t.Fatalf("32ms = %d samples, want 512", got)
	}
	if got := MsToSamples(20); got != 320 {
		t.Fatalf("20ms = %d samples, want 320", got)
	}
	if got := SamplesToMs(8000); got != 500 {
		t.Fatalf("8000 samples = %v ms, want 500", got)
	}
}

func TestVirtualFiresInOrderWithOwnDeadline(t *testing.T) {
	v := NewVirtual()
	var got []time.Duration
	rec := func() { got = append(got, v.Now()) }
	v.AfterFunc(30*time.Millisecond, rec)
	v.AfterFunc(10*time.Millisecond, rec)
	v.AfterFunc(20*time.Millisecond, rec)
	v.Advance(100 * time.Millisecond)
	want := []time.Duration{10 * time.Millisecond, 20 * time.Millisecond, 30 * time.Millisecond}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("fire times = %v, want %v", got, want)
	}
	if v.Now() != 100*time.Millisecond {
		t.Fatalf("now = %v, want 100ms", v.Now())
	}
}

func TestVirtualTieBreaksByCreationOrder(t *testing.T) {
	v := NewVirtual()
	var got []int
	for i := 0; i < 5; i++ {
		i := i
		v.AfterFunc(10*time.Millisecond, func() { got = append(got, i) })
	}
	v.Advance(10 * time.Millisecond)
	if !reflect.DeepEqual(got, []int{0, 1, 2, 3, 4}) {
		t.Fatalf("order = %v", got)
	}
}

func TestVirtualNestedTimerInsideWindow(t *testing.T) {
	v := NewVirtual()
	var got []time.Duration
	v.AfterFunc(10*time.Millisecond, func() {
		got = append(got, v.Now())
		v.AfterFunc(15*time.Millisecond, func() { got = append(got, v.Now()) })
	})
	v.Advance(50 * time.Millisecond)
	want := []time.Duration{10 * time.Millisecond, 25 * time.Millisecond}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("got %v want %v", got, want)
	}
}

func TestVirtualStopAndReset(t *testing.T) {
	v := NewVirtual()
	fired := 0
	tm := v.AfterFunc(10*time.Millisecond, func() { fired++ })
	if !tm.Stop() {
		t.Fatal("Stop should report active")
	}
	if tm.Stop() {
		t.Fatal("second Stop should report inactive")
	}
	v.Advance(20 * time.Millisecond)
	if fired != 0 {
		t.Fatal("stopped timer fired")
	}
	tm.Reset(5 * time.Millisecond) // now=20ms -> fires at 25ms
	v.Advance(4 * time.Millisecond)
	if fired != 0 {
		t.Fatal("fired early")
	}
	v.Advance(1 * time.Millisecond)
	if fired != 1 {
		t.Fatalf("fired = %d, want 1", fired)
	}
}

func TestVirtualChannelTimer(t *testing.T) {
	v := NewVirtual()
	tm := v.NewTimer(10 * time.Millisecond)
	select {
	case <-tm.C():
		t.Fatal("fired before advance")
	default:
	}
	v.Advance(10 * time.Millisecond)
	select {
	case <-tm.C():
	default:
		t.Fatal("did not fire")
	}
}

func TestVirtualAdvanceBackwardsIsNoop(t *testing.T) {
	v := NewVirtual()
	v.Advance(50 * time.Millisecond)
	v.AdvanceTo(10 * time.Millisecond)
	if v.Now() != 50*time.Millisecond {
		t.Fatalf("now = %v", v.Now())
	}
}

func TestVirtualSamples(t *testing.T) {
	v := NewVirtual()
	v.AdvanceSamples(512)
	if v.NowSamples() != 512 {
		t.Fatalf("samples = %d", v.NowSamples())
	}
}

func TestRealAfterFunc(t *testing.T) {
	r := NewReal()
	done := make(chan struct{})
	r.AfterFunc(5*time.Millisecond, func() { close(done) })
	select {
	case <-done:
	case <-time.After(2 * time.Second):
		t.Fatal("real AfterFunc did not fire")
	}
	if r.NowSamples() <= 0 {
		t.Fatal("real sample clock did not advance")
	}
}
