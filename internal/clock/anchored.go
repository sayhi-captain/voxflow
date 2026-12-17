package clock

import (
	"sync"
	"time"
)

// Anchored is the live-call clock. Timers use the wall clock, but NowSamples
// follows the ingested audio stream (design 4.1: the sample clock is the
// source of truth). Each ingested block calls Anchor(endPts); between anchors
// NowSamples interpolates with elapsed wall time. It never moves backwards.
//
// This keeps "silence since speech_end_ts" correct when mic packets arrive
// with a constant network latency or in bursts: both sides of that subtraction
// are in stream time.
type Anchored struct {
	*Real
	mu       sync.Mutex
	anchor   int64         // stream samples at anchorAt
	anchorAt time.Duration // wall offset at which anchor was taken
	last     int64         // last value returned, for monotonicity
	seen     bool
}

// NewAnchored returns an anchored clock backed by a fresh Real clock.
func NewAnchored() *Anchored { return &Anchored{Real: NewReal()} }

// Anchor records that the stream has been ingested up to sample position
// endPts as of now.
func (a *Anchored) Anchor(endPts int64) {
	now := a.Real.Now()
	a.mu.Lock()
	a.anchor, a.anchorAt, a.seen = endPts, now, true
	a.mu.Unlock()
}

// NowSamples returns the interpolated stream position. Before the first
// anchor it is plain wall time.
func (a *Anchored) NowSamples() int64 {
	now := a.Real.Now()
	a.mu.Lock()
	defer a.mu.Unlock()
	var v int64
	if a.seen {
		v = a.anchor + DurationToSamples(now-a.anchorAt)
	} else {
		v = DurationToSamples(now)
	}
	if v < a.last {
		v = a.last
	}
	a.last = v
	return v
}
