// Package pacer is the shared outbound pacer (design 4.1 item 8): one hashed
// timer wheel at 5 ms resolution emits due 20 ms frames for many sessions, so
// there are no per-session tickers.
//
// Phase 0 implements the wheel, registration and lateness accounting. The
// playout queue, send-ahead bound and flush/fade (design 4.8) are Phase 2.
package pacer

import (
	"context"
	"sync"
	"sync/atomic"
	"time"

	"github.com/sayhi-captain/voxflow/internal/audio"
	"github.com/sayhi-captain/voxflow/internal/clock"
	"github.com/sayhi-captain/voxflow/internal/telemetry"
)

const (
	// Tick is the wheel resolution.
	Tick = 5 * time.Millisecond
	// FramePeriodTicks is a 20 ms frame in wheel ticks.
	FramePeriodTicks = 4
	wheelSlots       = 256 // 1.28 s span; must be a multiple of FramePeriodTicks and > it
	// maxCatchUpTicks caps how far back Advance will replay missed frames after
	// an extreme pause (1.0 s = 50 frames) so a VM stall never triggers a storm.
	maxCatchUpTicks = 200
)

// Due describes one frame that is due now.
type Due struct {
	Session    uint32
	Seq        uint64
	PtsSamples int64 // Seq * 320
}

// Sink receives due frames. It is called outside the pacer lock, so it may
// call Add/Remove, but it must not block for long: it runs on the pacer
// goroutine for every session due in the tick.
type Sink func(Due)

type entry struct {
	session uint32
	seq     uint64
	due     int64 // absolute wheel tick
	sink    Sink
	removed bool
}

type fired struct {
	d    Due
	sink Sink
	tick int64
}

// Pacer is a hashed timer wheel. Add/Remove are safe from any goroutine;
// Advance must be called from a single goroutine.
type Pacer struct {
	mu      sync.Mutex
	slots   [wheelSlots][]*entry
	byID    map[uint32]*entry
	last    int64 // last processed tick
	scratch []fired
	wake    chan struct{}

	// LatenessMs records (actual fire time - scheduled time) per frame.
	LatenessMs *telemetry.Histogram
	frames     atomic.Uint64
}

// New returns an empty pacer positioned at tick 0.
func New() *Pacer {
	return &Pacer{
		byID:       make(map[uint32]*entry),
		wake:       make(chan struct{}, 1),
		LatenessMs: telemetry.NewHistogram(0.05, 2000), // 0..100 ms
	}
}

// Frames is the total number of frames emitted.
func (p *Pacer) Frames() uint64 { return p.frames.Load() }

// Sessions is the number of registered streams.
func (p *Pacer) Sessions() int {
	p.mu.Lock()
	defer p.mu.Unlock()
	return len(p.byID)
}

func tickOf(d time.Duration) int64 { return int64(d / Tick) }

// Add registers a 20 ms frame stream for session. Its first frame is due on
// the next wheel tick, offset by session%4 ticks so that sessions spread
// evenly across the four ticks of a frame period. Re-adding replaces.
func (p *Pacer) Add(session uint32, now time.Duration, sink Sink) {
	p.mu.Lock()
	if old := p.byID[session]; old != nil {
		old.removed = true
	}
	t := tickOf(now)
	if len(p.byID) == 0 && t > p.last {
		// Returning from idle: fast-forward the wheel cursor so Advance skips empty ticks.
		p.last = t
	}
	if t < p.last {
		t = p.last
	}
	e := &entry{session: session, sink: sink, due: t + 1 + int64(session%FramePeriodTicks)}
	p.byID[session] = e
	p.slots[e.due%wheelSlots] = append(p.slots[e.due%wheelSlots], e)
	p.mu.Unlock()
	select {
	case p.wake <- struct{}{}:
	default:
	}
}

// Remove stops a session's stream.
func (p *Pacer) Remove(session uint32) {
	p.mu.Lock()
	if e := p.byID[session]; e != nil {
		e.removed = true
		delete(p.byID, session)
	}
	p.mu.Unlock()
}

// Advance processes every wheel tick up to now, emitting due frames in tick
// order. If the caller stalls, all missed frames are emitted in a burst and
// their lateness is recorded. After warm-up it performs no allocations.
func (p *Pacer) fastForwardLocked(newLast int64) {
	for i := range p.slots {
		clear(p.slots[i])
		p.slots[i] = p.slots[i][:0]
	}
	p.last = newLast
	for _, e := range p.byID {
		if e.removed {
			continue
		}
		if e.due <= newLast {
			skipped := (newLast-e.due)/FramePeriodTicks + 1
			e.seq += uint64(skipped)
			e.due += skipped * FramePeriodTicks
		}
		p.slots[e.due%wheelSlots] = append(p.slots[e.due%wheelSlots], e)
	}
}

func (p *Pacer) Advance(now time.Duration) {
	target := tickOf(now)
	for {
		p.mu.Lock()
		if p.last >= target {
			p.mu.Unlock()
			return
		}
		if target-p.last > maxCatchUpTicks {
			p.fastForwardLocked(target - maxCatchUpTicks)
		}
		p.last++
		tick := p.last
		idx := tick % wheelSlots
		s := p.slots[idx]
		w := 0
		p.scratch = p.scratch[:0]
		for _, e := range s {
			if e.removed {
				continue
			}
			if e.due != tick {
				s[w] = e
				w++
				continue
			}
			p.scratch = append(p.scratch, fired{
				d:    Due{Session: e.session, Seq: e.seq, PtsSamples: int64(e.seq) * audio.Frame20ms},
				sink: e.sink,
				tick: tick,
			})
			e.seq++
			e.due += FramePeriodTicks
			ni := e.due % wheelSlots
			p.slots[ni] = append(p.slots[ni], e)
		}
		for i := w; i < len(s); i++ {
			s[i] = nil
		}
		p.slots[idx] = s[:w]
		p.mu.Unlock()

		for i := range p.scratch {
			f := &p.scratch[i]
			late := now - time.Duration(f.tick)*Tick
			p.LatenessMs.Observe(float64(late) / float64(time.Millisecond))
			p.frames.Add(1)
			f.sink(f.d)
		}
	}
}

// Run drives Advance from the wall clock until ctx is done. When no sessions
// are active it parks on the wake channel instead of polling every 5 ms.
func (p *Pacer) Run(ctx context.Context, clk clock.Clock) {
	for ctx.Err() == nil {
		if p.Sessions() == 0 {
			select {
			case <-ctx.Done():
				return
			case <-p.wake:
			}
			continue
		}
		now := clk.Now()
		p.Advance(now)
		next := time.Duration(tickOf(now)+1) * Tick
		if d := next - clk.Now(); d > 0 {
			timer := time.NewTimer(d)
			select {
			case <-timer.C:
			case <-ctx.Done():
				timer.Stop()
				return
			}
		}
	}
}
