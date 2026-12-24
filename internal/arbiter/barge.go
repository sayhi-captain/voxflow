package arbiter

import (
	"fmt"
	"strings"

	"github.com/sayhi-captain/voxflow/internal/clock"
)

// Barge-in strategy names.
const (
	BargeDisabled = "disabled"
	BargeVADOnly  = "vad_only"
	BargeTwoStage = "two_stage"
)

// BargeAction is the decision emitted by BargeArbiter on VAD, ASR, Tick, or
// ClassifyBackchannel inputs.
type BargeAction uint8

// BargeAction values emitted by BargeArbiter.
const (
	BargeNone BargeAction = iota
	BargeEchoSuspected
	BargeEnterPending
	BargeClassify
	BargeInterrupt
	BargeResume
)

// String returns the canonical lowercase label for a.
func (a BargeAction) String() string {
	switch a {
	case BargeEchoSuspected:
		return "echo_suspected"
	case BargeEnterPending:
		return "enter_pending"
	case BargeClassify:
		return "classify"
	case BargeInterrupt:
		return "interrupt"
	case BargeResume:
		return "resume"
	default:
		return "none"
	}
}

// BargeConfig configures the two-stage barge-in arbiter and echo gate
// (docs/phase2-barge-in-design.md sections 4.1 & 4.2).
type BargeConfig struct {
	Strategy               string
	OnsetGateMs            int
	DVerifyMs              int
	DLongMs                int
	FalseInterruptResumeMs int
	NoTextTimeoutMs        int
	RequireTextForDLong    bool
	BoundaryStartMs        int
	BoundaryEndMs          int
	AECWarmupMs            int
	EchoEnergyFloorDB      float64
	BCThreshold            float64
	DuckGain               float64
	DuckRampMs             int
	// EscapeMatcher is an optional caller-supplied hook for domain-specific
	// instant-interrupt phrases (e.g. "transfer to human"). Nil by default so
	// the core engine stays completely free of hardcoded language word lists.
	EscapeMatcher func(text string) bool
}

// DefaultBargeConfig returns production Phase 2 defaults.
func DefaultBargeConfig() BargeConfig {
	return BargeConfig{
		Strategy:               BargeDisabled,
		OnsetGateMs:            96,
		DVerifyMs:              450,
		DLongMs:                700,
		FalseInterruptResumeMs: 600,
		NoTextTimeoutMs:        1100,
		BoundaryStartMs:        500,
		BoundaryEndMs:          800,
		AECWarmupMs:            0,
		EchoEnergyFloorDB:      -32.0,
		BCThreshold:            0.75,
		DuckGain:               0.02,
		DuckRampMs:             20,
	}
}

// Normalize fills zero values with defaults and validates Strategy.
func (c BargeConfig) Normalize() (BargeConfig, error) {
	d := DefaultBargeConfig()
	if strings.TrimSpace(c.Strategy) == "" {
		c.Strategy = d.Strategy
	}
	c.Strategy = strings.ToLower(strings.TrimSpace(c.Strategy))
	switch c.Strategy {
	case BargeDisabled, BargeVADOnly, BargeTwoStage:
	default:
		return c, fmt.Errorf("arbiter: unknown barge-in strategy %q", c.Strategy)
	}
	if c.OnsetGateMs <= 0 {
		c.OnsetGateMs = d.OnsetGateMs
	}
	if c.DVerifyMs <= 0 {
		c.DVerifyMs = d.DVerifyMs
	}
	if c.DLongMs <= 0 {
		c.DLongMs = d.DLongMs
	}
	if c.DLongMs < c.DVerifyMs {
		c.DLongMs = c.DVerifyMs
	}
	if c.FalseInterruptResumeMs <= 0 {
		c.FalseInterruptResumeMs = d.FalseInterruptResumeMs
	}
	if c.NoTextTimeoutMs <= 0 {
		c.NoTextTimeoutMs = d.NoTextTimeoutMs
	}
	if c.BoundaryStartMs < 0 {
		c.BoundaryStartMs = 0
	}
	if c.BoundaryEndMs < 0 {
		c.BoundaryEndMs = 0
	}
	if c.AECWarmupMs < 0 {
		c.AECWarmupMs = 0
	}
	if c.EchoEnergyFloorDB == 0 {
		c.EchoEnergyFloorDB = d.EchoEnergyFloorDB
	}
	if c.BCThreshold <= 0 || c.BCThreshold > 1 {
		c.BCThreshold = d.BCThreshold
	}
	if c.DuckGain <= 0 || c.DuckGain > 1 {
		c.DuckGain = d.DuckGain
	}
	if c.DuckRampMs <= 0 {
		c.DuckRampMs = d.DuckRampMs
	}
	return c, nil
}

// BargeDecision is the outcome of one BargeArbiter step.
type BargeDecision struct {
	Action      BargeAction
	Reason      string
	OnsetTs     int64
	SpeechMs    uint32
	Text        string
	Confidence  float64
	IntentLabel string
	InferMs     uint32
}

// BargeArbiter implements the two-stage full-duplex barge-in state helper:
// Stage 1 (OnsetGate + EchoGate -> InterruptPending) and Stage 2 (escape
// keywords, ClassifyBackchannel, DLong sustained speech, and false-interrupt
// recovery timeout).
type BargeArbiter struct {
	cfg BargeConfig

	onsetGateSamples       int64
	dVerifySamples         int64
	dLongSamples           int64
	falseResumeSamples     int64
	noTextTimeoutSamples   int64
	lowEnergyResumeSamples int64
	boundaryStartSamp      int64
	aecWarmupSamples       int64

	sessionStartTs int64
	agentStartTs   int64
	interruptible  bool

	// Echo gate energy tracking (dBFS) — SNR-adaptive across headsets,
	// speakerphones, and 8 kHz PSTN lines.
	lastMicDB            float64
	hasMicEnergy         bool
	lastRefDB            float64
	hasRefEnergy         bool
	noiseFloorDB         float64
	noiseFrames          int
	speechPeakDB         float64
	speechFrames         int
	pendingPeakDB        float64
	falseBargeCount      int
	echoFloorBoostDB     float64
	echoRefMarginBoostDB float64

	// Active overlap tracking
	onsetActive        bool
	onsetStartTs       int64
	speechEnded        bool
	speechEndTs        int64
	pendingStartTs     int64
	lowEnergyStartTs   int64
	pendingText        string
	classifiedText     string
	classifyDispatched bool
	dVerifyDispatched  bool
	echoBlockedActive  bool
}

// NewBargeArbiter constructs a BargeArbiter from cfg.
func NewBargeArbiter(cfg BargeConfig) (*BargeArbiter, error) {
	norm, err := cfg.Normalize()
	if err != nil {
		return nil, err
	}
	return &BargeArbiter{
		cfg:                    norm,
		onsetGateSamples:       clock.MsToSamples(int64(norm.OnsetGateMs)),
		dVerifySamples:         clock.MsToSamples(int64(norm.DVerifyMs)),
		dLongSamples:           clock.MsToSamples(int64(norm.DLongMs)),
		falseResumeSamples:     clock.MsToSamples(int64(norm.FalseInterruptResumeMs)),
		noTextTimeoutSamples:   clock.MsToSamples(int64(norm.NoTextTimeoutMs)),
		lowEnergyResumeSamples: clock.MsToSamples(defaultLowEnergyResumeMs),
		boundaryStartSamp:      clock.MsToSamples(int64(norm.BoundaryStartMs)),
		aecWarmupSamples:       clock.MsToSamples(int64(norm.AECWarmupMs)),
		interruptible:          true,
		lastMicDB:              -120,
		lastRefDB:              -120,
		pendingPeakDB:          -120,
	}, nil
}

// Config returns the normalized barge-in configuration.
func (b *BargeArbiter) Config() BargeConfig { return b.cfg }

// Strategy returns the active barge-in strategy name.
func (b *BargeArbiter) Strategy() string { return b.cfg.Strategy }

// Enabled reports whether barge-in detection is active.
func (b *BargeArbiter) Enabled() bool { return b != nil && b.cfg.Strategy != BargeDisabled }

// SetAdaptiveTuning updates DLongMs and BCThreshold dynamically for the active session.
func (b *BargeArbiter) SetAdaptiveTuning(dLongMs int, bcThreshold float64) {
	if b == nil {
		return
	}
	if dLongMs > 0 {
		if dLongMs < b.cfg.OnsetGateMs {
			dLongMs = b.cfg.OnsetGateMs
		}
		b.cfg.DLongMs = dLongMs
		b.dLongSamples = clock.MsToSamples(int64(dLongMs))
	}
	if bcThreshold > 0 && bcThreshold <= 1 {
		b.cfg.BCThreshold = bcThreshold
	}
}

// AcceptingASR reports whether an echo-clean user speech onset is currently
// active during agent playback, gating out stale trailing ASR from prior turns.
func (b *BargeArbiter) AcceptingASR() bool {
	return b != nil && b.onsetActive && !b.echoBlockedActive
}

// OnSessionStart anchors the AEC warmup clock.
func (b *BargeArbiter) OnSessionStart(ts int64) {
	b.sessionStartTs = ts
}

// OnAgentStart resets per-turn barge state when agent audio begins.
func (b *BargeArbiter) OnAgentStart(ts int64, interruptible bool) {
	b.agentStartTs = ts
	b.interruptible = interruptible
	b.ResetPending()
}

// OnAgentEnd clears agent reference energy and pending barge state.
func (b *BargeArbiter) OnAgentEnd() {
	b.hasRefEnergy = false
	b.lastRefDB = -120
	b.ResetPending()
}

// ResetPending clears active onset/pending arbitration tracking.
func (b *BargeArbiter) ResetPending() {
	b.onsetActive = false
	b.onsetStartTs = 0
	b.speechEnded = false
	b.speechEndTs = 0
	b.pendingStartTs = 0
	b.lowEnergyStartTs = 0
	b.pendingPeakDB = -120.0
	b.pendingText = ""
	b.classifiedText = ""
	b.classifyDispatched = false
	b.dVerifyDispatched = false
	b.echoBlockedActive = false
}
