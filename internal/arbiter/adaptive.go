package arbiter

import (
	"strings"
)

// AdaptiveEndpoint is implemented by endpoint policies whose maximum silence
// window can be tuned online per session.
type AdaptiveEndpoint interface {
	WMaxSamples() int64
	SetWMaxSamples(samples int64)
}

// AdaptiveAdjustment describes a single per-session online tuning step.
type AdaptiveAdjustment struct {
	Target      string // "endpoint" | "barge_in"
	Reason      string
	WMaxMs      int
	DLongMs     int
	BCThreshold float64
}

// SessionAdapter tracks per-call speaking rhythm and barge-in habits to
// dynamically adjust endpoint WMaxMs and barge-in sensitivity without global
// parameter retuning. It is strictly scoped to one Session.
type SessionAdapter struct {
	baseWMaxMs    int
	minWMaxMs     int
	maxWMaxMs     int
	curWMaxMs     int
	cleanStreak   int
	pauseEMA      float64
	hasPauseEMA   bool

	baseDLongMs      int
	baseBCThreshold  float64
	curDLongMs       int
	curBCThreshold   float64
	bcInterruptCount int
	bcResumeCount    int
}

// NewSessionAdapter constructs a per-session adapter anchored at the
// configured base thresholds.
func NewSessionAdapter(baseWMaxMs, baseDLongMs int, baseBCThreshold float64) *SessionAdapter {
	if baseWMaxMs <= 0 {
		baseWMaxMs = 1200
	}
	minW := 900
	if baseWMaxMs < minW {
		minW = baseWMaxMs
	}
	maxW := 1800
	if baseWMaxMs > maxW {
		maxW = baseWMaxMs
	}
	if baseDLongMs <= 0 {
		baseDLongMs = 500
	}
	if baseBCThreshold <= 0 || baseBCThreshold > 1 {
		baseBCThreshold = 0.75
	}
	return &SessionAdapter{
		baseWMaxMs:      baseWMaxMs,
		minWMaxMs:       minW,
		maxWMaxMs:       maxW,
		curWMaxMs:       baseWMaxMs,
		baseDLongMs:     baseDLongMs,
		baseBCThreshold: baseBCThreshold,
		curDLongMs:      baseDLongMs,
		curBCThreshold:  baseBCThreshold,
	}
}

// WMaxMs returns the current adapted maximum silence window in milliseconds.
func (a *SessionAdapter) WMaxMs() int { return a.curWMaxMs }

// BargeParams returns the current adapted (DLongMs, BCThreshold).
func (a *SessionAdapter) BargeParams() (int, float64) { return a.curDLongMs, a.curBCThreshold }

// OnSpeechResumed records an intra-turn pause where the user resumed speaking
// before commit. Long thinking pauses expand WMaxMs so mid-sentence hesitations
// are not prematurely cut off.
func (a *SessionAdapter) OnSpeechResumed(pauseMs float64) (AdaptiveAdjustment, bool) {
	if pauseMs <= 0 {
		return AdaptiveAdjustment{}, false
	}
	if !a.hasPauseEMA {
		a.pauseEMA = pauseMs
		a.hasPauseEMA = true
	} else {
		a.pauseEMA = 0.6*a.pauseEMA + 0.4*pauseMs
	}
	if pauseMs < float64(a.curWMaxMs)*0.60 {
		return AdaptiveAdjustment{}, false
	}
	a.cleanStreak = 0
	next := a.curWMaxMs + 200
	if next > a.maxWMaxMs {
		next = a.maxWMaxMs
	}
	if next == a.curWMaxMs {
		return AdaptiveAdjustment{}, false
	}
	a.curWMaxMs = next
	return AdaptiveAdjustment{
		Target: "endpoint",
		Reason: "intra_turn_pause",
		WMaxMs: a.curWMaxMs,
	}, true
}

// OnLateContinuation records that the user resumed speaking immediately after
// a premature commit, expanding WMaxMs more aggressively.
func (a *SessionAdapter) OnLateContinuation() (AdaptiveAdjustment, bool) {
	a.cleanStreak = 0
	next := a.curWMaxMs + 250
	if next > a.maxWMaxMs {
		next = a.maxWMaxMs
	}
	if next == a.curWMaxMs {
		return AdaptiveAdjustment{}, false
	}
	a.curWMaxMs = next
	return AdaptiveAdjustment{
		Target: "endpoint",
		Reason: "late_continuation",
		WMaxMs: a.curWMaxMs,
	}, true
}

// OnCleanCommit records a smooth turn completion without premature cut-off.
// After 3 consecutive clean turns, WMaxMs gently relaxes toward the snappy floor.
func (a *SessionAdapter) OnCleanCommit() (AdaptiveAdjustment, bool) {
	a.cleanStreak++
	if a.cleanStreak < 3 || a.curWMaxMs <= a.minWMaxMs {
		return AdaptiveAdjustment{}, false
	}
	a.cleanStreak = 0
	next := a.curWMaxMs - 100
	if next < a.minWMaxMs {
		next = a.minWMaxMs
	}
	if next == a.curWMaxMs {
		return AdaptiveAdjustment{}, false
	}
	a.curWMaxMs = next
	return AdaptiveAdjustment{
		Target: "endpoint",
		Reason: "clean_turns_relax",
		WMaxMs: a.curWMaxMs,
	}, true
}

// OnBargeInterrupt records a confirmed user interruption. When a speaker
// repeatedly initiates real interruptions with discourse markers ("yeah",
// "okay", "嗯", "好的") and gets delayed until d_long, tighten DLongMs and
// raise BCThreshold for this session so barge-in becomes immediately snappy.
func (a *SessionAdapter) OnBargeInterrupt(reason, text string) (AdaptiveAdjustment, bool) {
	a.bcResumeCount = 0
	if reason != "d_long" && reason != "classifier_interrupt" {
		return AdaptiveAdjustment{}, false
	}
	if !startsWithBackchannelToken(text) {
		return AdaptiveAdjustment{}, false
	}
	a.bcInterruptCount++
	if a.bcInterruptCount < 2 {
		return AdaptiveAdjustment{}, false
	}
	targetDLong := 250
	if targetDLong > a.baseDLongMs {
		targetDLong = a.baseDLongMs
	}
	// Keep targetBC strictly below the classifier's pure-backchannel ceiling
	// (0.93) so unambiguous standalone backchannels can still be filtered while
	// ambiguous/multi-word ones (<= 0.88) interrupt immediately.
	targetBC := 0.90
	if targetBC < a.baseBCThreshold {
		targetBC = a.baseBCThreshold
	}
	if a.curDLongMs == targetDLong && a.curBCThreshold == targetBC {
		return AdaptiveAdjustment{}, false
	}
	a.curDLongMs = targetDLong
	a.curBCThreshold = targetBC
	return AdaptiveAdjustment{
		Target:      "barge_in",
		Reason:      "frequent_dlong_barge",
		DLongMs:     a.curDLongMs,
		BCThreshold: a.curBCThreshold,
	}, true
}

// OnBargeResume records a confirmed backchannel/noise resume. Two consecutive
// resumes restore the base conservative barge-in thresholds if previously tightened.
func (a *SessionAdapter) OnBargeResume() (AdaptiveAdjustment, bool) {
	a.bcInterruptCount = 0
	a.bcResumeCount++
	if a.bcResumeCount < 2 {
		return AdaptiveAdjustment{}, false
	}
	if a.curDLongMs == a.baseDLongMs && a.curBCThreshold == a.baseBCThreshold {
		return AdaptiveAdjustment{}, false
	}
	a.curDLongMs = a.baseDLongMs
	a.curBCThreshold = a.baseBCThreshold
	return AdaptiveAdjustment{
		Target:      "barge_in",
		Reason:      "backchannel_resumes_restore",
		DLongMs:     a.curDLongMs,
		BCThreshold: a.curBCThreshold,
	}, true
}

func startsWithBackchannelToken(text string) bool {
	s := strings.TrimSpace(strings.ToLower(text))
	if s == "" {
		return false
	}
	fields := strings.Fields(strings.Trim(s, ".,!?;:。，！？"))
	if len(fields) == 0 {
		return false
	}
	first := strings.Trim(fields[0], ".,!?;:。，！？")
	switch first {
	case "yeah", "yea", "yep", "yes", "ok", "okay", "uh-huh", "mm-hmm", "right", "sure", "嗯", "嗯嗯", "好的", "好", "对", "行", "哦":
		return true
	}
	return false
}
