package pacer

import (
	"testing"
	"time"
)

func ms(n int) time.Duration { return time.Duration(n) * time.Millisecond }

func TestFramesEvery20ms(t *testing.T) {
	p := New()
	var got []Due
	p.Add(0, 0, func(d Due) { got = append(got, d) })
	for now := Tick; now <= ms(200); now += Tick {
		p.Advance(now)
	}
	// session 0: first due tick 1 (5 ms), then every 4 ticks => 5,25,...,185 ms.
	if len(got) != 10 {
		t.Fatalf("frames = %d, want 10", len(got))
	}
	for i, d := range got {
		if d.Seq != uint64(i) || d.PtsSamples != int64(i)*320 {
			t.Fatalf("frame %d = %+v", i, d)
		}
	}
	if p.LatenessMs.Max() != 0 {
		t.Fatalf("lateness = %v, want 0 on exact advances", p.LatenessMs.Max())
	}
}

func TestRemoveStopsStream(t *testing.T) {
	p := New()
	n := 0
	p.Add(1, 0, func(Due) { n++ })
	p.Advance(ms(100))
	before := n
	p.Remove(1)
	p.Advance(ms(1000))
	if n != before || p.Sessions() != 0 {
		t.Fatalf("n=%d before=%d sessions=%d", n, before, p.Sessions())
	}
}

func TestStallEmitsBurstAndRecordsLateness(t *testing.T) {
	p := New()
	n := 0
	p.Add(0, 0, func(Due) { n++ })
	p.Advance(ms(5))   // first frame on time
	p.Advance(ms(505)) // caller stalled for 500 ms: 25 missed frames arrive together
	if n != 1+25 {
		t.Fatalf("frames = %d, want 26", n)
	}
	if p.LatenessMs.Max() < 400 || p.LatenessMs.Quantile(0.99) < 50 {
		t.Fatalf("stall not reflected in lateness: max=%v", p.LatenessMs.Max())
	}
}

func TestManySessionsHitFiftyFPS(t *testing.T) {
	p := New()
	const sessions = 1000
	counts := make([]int, sessions)
	for i := 0; i < sessions; i++ {
		i := i
		p.Add(uint32(i), 0, func(Due) { counts[i]++ })
	}
	for now := Tick; now <= 2*time.Second; now += Tick {
		p.Advance(now)
	}
	for i, c := range counts {
		if c < 99 || c > 100 { // 2 s at 50 fps, +/- phase offset
			t.Fatalf("session %d frames = %d, want ~100", i, c)
		}
	}
}

func TestSinkMayRemoveItself(t *testing.T) {
	p := New()
	n := 0
	p.Add(3, 0, func(d Due) {
		n++
		if n == 2 {
			p.Remove(d.Session)
		}
	})
	p.Advance(ms(500))
	if n != 2 {
		t.Fatalf("n = %d, want 2", n)
	}
}

func TestReAddReplaces(t *testing.T) {
	p := New()
	a, b := 0, 0
	p.Add(5, 0, func(Due) { a++ })
	p.Add(5, 0, func(Due) { b++ })
	p.Advance(ms(100))
	if a != 0 || b == 0 {
		t.Fatalf("a=%d b=%d", a, b)
	}
}

// Zero-allocation guard (design 4.1 item 9) after one full wheel lap of warm-up.
func TestPacerAdvanceAllocs(t *testing.T) {
	p := New()
	var sum uint64
	sink := func(d Due) { sum += d.Seq }
	for i := 0; i < 500; i++ {
		p.Add(uint32(i), 0, sink)
	}
	now := time.Duration(0)
	for i := 0; i < 600; i++ { // warm up > 256 ticks
		now += Tick
		p.Advance(now)
	}
	allocs := testing.AllocsPerRun(1000, func() {
		now += Tick
		p.Advance(now)
	})
	if allocs != 0 {
		t.Fatalf("Advance allocs/op = %v, want 0", allocs)
	}
}

func TestExtremeStallIsCapped(t *testing.T) {
	p := New()
	n := 0
	p.Add(0, 0, func(Due) { n++ })
	p.Advance(ms(5))
	// Simulate a 10 s VM pause; catch-up must be bounded to maxCatchUpTicks (50 frames).
	p.Advance(10*time.Second + ms(5))
	if n > 1+maxCatchUpTicks/FramePeriodTicks+1 {
		t.Fatalf("extreme stall emitted %d frames, expected bounded catch-up", n)
	}
	if n < 10 {
		t.Fatalf("expected bounded catch-up frames to still emit, got %d", n)
	}
}

func BenchmarkAdvance1000Sessions(b *testing.B) {
	p := New()
	sink := func(Due) {}
	for i := 0; i < 1000; i++ {
		p.Add(uint32(i), 0, sink)
	}
	now := time.Duration(0)
	for i := 0; i < 600; i++ {
		now += Tick
		p.Advance(now)
	}
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		now += Tick
		p.Advance(now)
	}
}
