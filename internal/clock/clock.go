// Package clock provides the injectable Clock from design section 6.1/7.2.
//
// All silence and verification timers in the kernel go through Clock so that
// a "virtual" run advances as fast as processing allows and is repeatable
// bit-for-bit, while a "realtime" run uses the wall clock for pacing.
package clock

import "time"

// SampleRate is the normalized kernel sample rate (design 4.1 item 2).
const SampleRate = 16000

// Timer is a one-shot timer. C is nil for timers created by AfterFunc.
type Timer interface {
	C() <-chan time.Time
	// Stop prevents the timer from firing. It reports whether it was active.
	Stop() bool
	// Reset reschedules the timer d from now. It reports whether it was active.
	Reset(d time.Duration) bool
}

// Clock abstracts time: real for live runs, virtual for deterministic replay.
type Clock interface {
	// Now is the monotonic offset since the clock's epoch.
	Now() time.Duration
	// NowSamples is the sample-clock position (16 kHz) of Now.
	NowSamples() int64
	NewTimer(d time.Duration) Timer
	// AfterFunc calls f once d has elapsed. On a virtual clock f runs
	// synchronously inside Advance*, in deadline order.
	AfterFunc(d time.Duration, f func()) Timer
}

// SamplesToDuration converts a sample count at 16 kHz to a duration (exact
// for any integer sample count because 1 sample = 62.5 us).
func SamplesToDuration(n int64) time.Duration {
	return time.Duration(n) * (time.Second / SampleRate)
}

// DurationToSamples converts a duration to samples at 16 kHz (truncating).
func DurationToSamples(d time.Duration) int64 {
	return d.Nanoseconds() * SampleRate / int64(time.Second)
}

// SamplesToMs converts samples to fractional milliseconds.
func SamplesToMs(n int64) float64 {
	return float64(n) * 1000 / SampleRate
}

// MsToSamples converts milliseconds to samples.
func MsToSamples(ms int64) int64 {
	return ms * SampleRate / 1000
}
