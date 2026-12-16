// Package arbiter holds the endpointing (Layer 1) policies. Phase 0 provides
// only the fixed-silence baseline (design 4.4 arm `fixed`); the dynamic EOU
// window, barge-in and intent layers arrive in later phases behind the same
// Endpoint seam.
package arbiter

// Decision is the outcome of an endpoint check at one tick.
type Decision struct {
	Commit bool
	// SpeechEndTs is the acoustic end of the speech the commit refers to.
	SpeechEndTs int64
	// SilenceSamples is the silence elapsed since SpeechEndTs at decision time.
	SilenceSamples int64
}

// Endpoint decides when a user turn ends. All times are sample-clock values;
// Tick is called once per 32 ms VAD tick (so decisions are quantized to the
// tick, adding up to 32 ms to S1 as noted in design 4.5).
type Endpoint interface {
	OnSpeechStart(ts int64)
	// OnSpeechEnd receives the acoustic end timestamp (not the decision time).
	OnSpeechEnd(ts int64)
	Tick(nowSamples int64) Decision
}

// Fixed commits once silence since the acoustic speech end reaches a fixed
// window. It commits at most once per speech end.
type Fixed struct {
	window int64
	speech bool
	armed  bool
	endTs  int64
}

// NewFixed returns a fixed-silence policy with the window in samples.
func NewFixed(windowSamples int64) *Fixed { return &Fixed{window: windowSamples} }

func (f *Fixed) OnSpeechStart(int64) {
	f.speech = true
	f.armed = false
}

func (f *Fixed) OnSpeechEnd(ts int64) {
	f.speech = false
	f.armed = true
	f.endTs = ts
}

func (f *Fixed) Tick(now int64) Decision {
	if !f.armed || f.speech {
		return Decision{}
	}
	sil := now - f.endTs
	if sil < f.window {
		return Decision{}
	}
	f.armed = false
	return Decision{Commit: true, SpeechEndTs: f.endTs, SilenceSamples: sil}
}
