package clock

import (
	"container/heap"
	"sync"
	"time"
)

// Virtual is a deterministic Clock. Time only moves when Advance* is called;
// due timers fire in (deadline, creation order) order and observe Now() equal
// to their own deadline while firing.
type Virtual struct {
	mu  sync.Mutex
	now time.Duration
	seq uint64
	h   timerHeap
}

// NewVirtual returns a virtual clock at t=0.
func NewVirtual() *Virtual { return &Virtual{} }

// Now returns the current virtual clock position.
func (v *Virtual) Now() time.Duration {
	v.mu.Lock()
	defer v.mu.Unlock()
	return v.now
}

// NowSamples returns the current virtual clock position in 16 kHz samples.
func (v *Virtual) NowSamples() int64 { return DurationToSamples(v.Now()) }

// NewTimer schedules a virtual timer firing after d.
func (v *Virtual) NewTimer(d time.Duration) Timer {
	t := &vtimer{v: v, ch: make(chan time.Time, 1)}
	v.schedule(t, d)
	return t
}

// AfterFunc schedules f to run when virtual time advances by d.
func (v *Virtual) AfterFunc(d time.Duration, f func()) Timer {
	t := &vtimer{v: v, fn: f}
	v.schedule(t, d)
	return t
}

// Advance moves time forward by d, firing due timers.
func (v *Virtual) Advance(d time.Duration) { v.AdvanceTo(v.Now() + d) }

// AdvanceSamples moves time forward by n samples.
func (v *Virtual) AdvanceSamples(n int64) { v.Advance(SamplesToDuration(n)) }

// AdvanceToSamples moves time to the absolute sample position n.
func (v *Virtual) AdvanceToSamples(n int64) { v.AdvanceTo(SamplesToDuration(n)) }

// AdvanceTo moves time to t (no-op if t is in the past), firing due timers in
// order. Timers scheduled by callbacks inside the window also fire if due.
func (v *Virtual) AdvanceTo(t time.Duration) {
	for {
		v.mu.Lock()
		if len(v.h) == 0 || v.h[0].when > t {
			if t > v.now {
				v.now = t
			}
			v.mu.Unlock()
			return
		}
		tm := heap.Pop(&v.h).(*vtimer)
		tm.active = false
		if tm.when > v.now {
			v.now = tm.when
		}
		fire := tm.fn
		ch := tm.ch
		when := tm.when
		v.mu.Unlock()

		if fire != nil {
			fire()
		} else {
			select {
			case ch <- time.Time{}.Add(when):
			default:
			}
		}
	}
}

func (v *Virtual) schedule(t *vtimer, d time.Duration) {
	if d < 0 {
		d = 0
	}
	v.mu.Lock()
	v.seq++
	t.seq = v.seq
	t.when = v.now + d
	t.active = true
	heap.Push(&v.h, t)
	v.mu.Unlock()
}

type vtimer struct {
	v      *Virtual
	when   time.Duration
	seq    uint64
	idx    int
	active bool
	fn     func()
	ch     chan time.Time
}

func (t *vtimer) C() <-chan time.Time {
	if t.fn != nil {
		return nil
	}
	return t.ch
}

func (t *vtimer) Stop() bool {
	t.v.mu.Lock()
	defer t.v.mu.Unlock()
	if !t.active {
		return false
	}
	heap.Remove(&t.v.h, t.idx)
	t.active = false
	return true
}

func (t *vtimer) Reset(d time.Duration) bool {
	t.v.mu.Lock()
	was := t.active
	if was {
		heap.Remove(&t.v.h, t.idx)
		t.active = false
	}
	t.v.mu.Unlock()
	t.v.schedule(t, d)
	return was
}

type timerHeap []*vtimer

func (h timerHeap) Len() int { return len(h) }
func (h timerHeap) Less(i, j int) bool {
	if h[i].when != h[j].when {
		return h[i].when < h[j].when
	}
	return h[i].seq < h[j].seq
}
func (h timerHeap) Swap(i, j int) {
	h[i], h[j] = h[j], h[i]
	h[i].idx = i
	h[j].idx = j
}
func (h *timerHeap) Push(x any) {
	t := x.(*vtimer)
	t.idx = len(*h)
	*h = append(*h, t)
}
func (h *timerHeap) Pop() any {
	old := *h
	n := len(old)
	t := old[n-1]
	old[n-1] = nil
	*h = old[:n-1]
	return t
}
