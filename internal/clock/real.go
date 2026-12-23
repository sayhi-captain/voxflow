package clock

import "time"

// Real is a wall-clock Clock. Its epoch is the moment it was created.
type Real struct {
	start time.Time
}

// NewReal returns a real clock whose epoch is now.
func NewReal() *Real { return &Real{start: time.Now()} }

// Now returns elapsed wall time since the clock epoch.
func (r *Real) Now() time.Duration { return time.Since(r.start) }

// NowSamples returns elapsed wall time expressed in 16 kHz samples.
func (r *Real) NowSamples() int64 { return DurationToSamples(r.Now()) }

// NewTimer creates a wall-clock timer firing after d.
func (r *Real) NewTimer(d time.Duration) Timer {
	return &realTimer{t: time.NewTimer(d)}
}

// AfterFunc schedules f to run after wall-clock duration d.
func (r *Real) AfterFunc(d time.Duration, f func()) Timer {
	return &realTimer{t: time.AfterFunc(d, f), fn: true}
}

type realTimer struct {
	t  *time.Timer
	fn bool
}

func (t *realTimer) C() <-chan time.Time {
	if t.fn {
		return nil
	}
	return t.t.C
}

func (t *realTimer) Stop() bool                 { return t.t.Stop() }
func (t *realTimer) Reset(d time.Duration) bool { return t.t.Reset(d) }
