package arbiter

import (
	"fmt"
	"math"
	"strings"
	"unicode"

	"github.com/sayhi-captain/voxflow/internal/clock"
	"github.com/sayhi-captain/voxflow/internal/provider"
	"github.com/sayhi-captain/voxflow/internal/vad"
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

const (
	BargeNone BargeAction = iota
	BargeEchoSuspected
	BargeEnterPending
	BargeClassify
	BargeInterrupt
	BargeResume
)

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
}

// DefaultBargeConfig returns production Phase 2 defaults.
func DefaultBargeConfig() BargeConfig {
	return BargeConfig{
		Strategy:               BargeDisabled,
		OnsetGateMs:            96,
		DVerifyMs:              450,
		DLongMs:                700,
		FalseInterruptResumeMs: 600,
		NoTextTimeoutMs:        1500,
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
}

// BargeArbiter implements the two-stage full-duplex barge-in state helper:
// Stage 1 (OnsetGate + EchoGate -> InterruptPending) and Stage 2 (escape
// keywords, ClassifyBackchannel, DLong sustained speech, and false-interrupt
// recovery timeout).
type BargeArbiter struct {
	cfg BargeConfig

	onsetGateSamples     int64
	dVerifySamples       int64
	dLongSamples         int64
	falseResumeSamples   int64
	noTextTimeoutSamples int64
	boundaryStartSamp    int64
	aecWarmupSamples     int64

	sessionStartTs int64
	agentStartTs   int64
	interruptible  bool

	// Echo gate energy tracking (dBFS)
	lastMicDB    float64
	hasMicEnergy bool
	lastRefDB    float64
	hasRefEnergy bool
	noiseFloorDB float64
	noiseFrames  int

	// Active overlap tracking
	onsetActive        bool
	onsetStartTs       int64
	speechEnded        bool
	speechEndTs        int64
	pendingStartTs     int64
	pendingText        string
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
		cfg:                  norm,
		onsetGateSamples:     clock.MsToSamples(int64(norm.OnsetGateMs)),
		dVerifySamples:       clock.MsToSamples(int64(norm.DVerifyMs)),
		dLongSamples:         clock.MsToSamples(int64(norm.DLongMs)),
		falseResumeSamples:   clock.MsToSamples(int64(norm.FalseInterruptResumeMs)),
		noTextTimeoutSamples: clock.MsToSamples(int64(norm.NoTextTimeoutMs)),
		boundaryStartSamp:    clock.MsToSamples(int64(norm.BoundaryStartMs)),
		aecWarmupSamples:     clock.MsToSamples(int64(norm.AECWarmupMs)),
		interruptible:        true,
		lastMicDB:            -120,
		lastRefDB:            -120,
	}, nil
}

func (b *BargeArbiter) Config() BargeConfig { return b.cfg }
func (b *BargeArbiter) Strategy() string    { return b.cfg.Strategy }
func (b *BargeArbiter) Enabled() bool       { return b != nil && b.cfg.Strategy != BargeDisabled }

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
	b.pendingText = ""
	b.classifyDispatched = false
	b.dVerifyDispatched = false
	b.echoBlockedActive = false
}

// OnMicBlock updates recent microphone block energy (dBFS) and the online
// ambient noise-floor estimate for the EchoGate.
func (b *BargeArbiter) OnMicBlock(pcm []int16) {
	if len(pcm) == 0 {
		return
	}
	db := blockRMSdBFS(pcm)
	b.lastMicDB = db
	b.hasMicEnergy = true

	// Track ambient background noise floor strictly from quiet silence frames
	// (below -36 dBFS when neither user nor agent is active) so normal user
	// speech can never pollute the floor and block barge-in.
	if !b.onsetActive && (!b.hasRefEnergy || b.lastRefDB < -35.0) && db < -36.0 {
		clamped := math.Max(-65.0, math.Min(-36.0, db))
		if b.noiseFrames == 0 {
			b.noiseFloorDB = clamped
			b.noiseFrames = 1
		} else {
			b.noiseFloorDB = 0.95*b.noiseFloorDB + 0.05*clamped
			b.noiseFrames++
		}
	}
}

// OnAgentAudio updates recent outbound agent PCM energy (dBFS) for the EchoGate.
func (b *BargeArbiter) OnAgentAudio(pcm []int16) {
	if len(pcm) == 0 {
		return
	}
	b.lastRefDB = blockRMSdBFS(pcm)
	b.hasRefEnergy = true
}

func blockRMSdBFS(pcm []int16) float64 {
	if len(pcm) == 0 {
		return -120.0
	}
	var sum float64
	for _, s := range pcm {
		v := float64(s) / 32768.0
		sum += v * v
	}
	rms := math.Sqrt(sum / float64(len(pcm)))
	if rms < 1e-6 {
		return -120.0
	}
	return 20.0 * math.Log10(rms)
}

func (b *BargeArbiter) effectiveEchoFloorDB() float64 {
	floor := b.cfg.EchoEnergyFloorDB
	if b.noiseFrames < 10 {
		return floor
	}
	// Quiet headset/room: allow softer speech while keeping a safe -38 dBFS floor.
	// Never raise above cfg.EchoEnergyFloorDB so normal speech is never blocked.
	if b.noiseFloorDB < -48.0 {
		if quietFloor := math.Max(-38.0, b.noiseFloorDB+14.0); quietFloor < floor {
			return quietFloor
		}
	}
	return floor
}

func (b *BargeArbiter) isEchoSuspected(now int64) (bool, string) {
	if b.aecWarmupSamples > 0 && now-b.sessionStartTs < b.aecWarmupSamples {
		return true, "aec_warmup"
	}
	if b.hasMicEnergy && b.lastMicDB < b.effectiveEchoFloorDB() {
		return true, "below_energy_floor"
	}
	// If agent is playing loudly and mic level is much weaker (> 14 dB below ref),
	// treat as residual acoustic bleed rather than double-talk.
	if b.hasMicEnergy && b.hasRefEnergy && b.lastRefDB > -28.0 && b.lastMicDB < b.lastRefDB-14.0 {
		return true, "residual_echo"
	}
	return false, ""
}

func (b *BargeArbiter) inStartBoundary(now int64) bool {
	return b.boundaryStartSamp > 0 && b.agentStartTs > 0 && (now-b.agentStartTs) < b.boundaryStartSamp
}

// OnVAD consumes a VAD block result while Speaking or InterruptPending.
func (b *BargeArbiter) OnVAD(r vad.Result, speaking, pending bool, now int64) BargeDecision {
	if !b.Enabled() || (!speaking && !pending) || !b.interruptible {
		return BargeDecision{}
	}

	switch r.Event {
	case vad.EventSpeechStart:
		if speaking {
			if suspect, reason := b.isEchoSuspected(now); suspect {
				b.echoBlockedActive = true
				return BargeDecision{Action: BargeEchoSuspected, Reason: reason, OnsetTs: r.EventTs}
			}
			b.echoBlockedActive = false
			b.onsetActive = true
			b.onsetStartTs = r.EventTs
			b.speechEnded = false
			b.speechEndTs = 0
			return b.checkOnsetGate(now)
		}
		if pending {
			// User resumed speaking during InterruptPending.
			b.speechEnded = false
			b.speechEndTs = 0
		}

	case vad.EventSpeechEnd:
		if speaking {
			b.onsetActive = false
			b.echoBlockedActive = false
			return BargeDecision{}
		}
		if pending {
			b.speechEnded = true
			b.speechEndTs = r.EventTs
			speechMs := b.currentSpeechMs(r.EventTs)
			if b.cfg.Strategy == BargeTwoStage && !b.classifyDispatched {
				if b.pendingText != "" {
					b.classifyDispatched = true
					return BargeDecision{
						Action:   BargeClassify,
						Reason:   "speech_end_with_text",
						OnsetTs:  b.onsetStartTs,
						SpeechMs: speechMs,
						Text:     b.pendingText,
					}
				}
			}
		}

	default:
		if speaking && b.onsetActive && r.Speaking {
			return b.checkOnsetGate(now)
		}
	}
	return BargeDecision{}
}

func (b *BargeArbiter) checkOnsetGate(now int64) BargeDecision {
	if !b.onsetActive {
		return BargeDecision{}
	}
	if now-b.onsetStartTs < b.onsetGateSamples {
		return BargeDecision{}
	}
	// Re-verify EchoGate at the end of the onset window so a single transient
	// click followed by quiet background noise does not enter InterruptPending.
	if suspect, reason := b.isEchoSuspected(now); suspect {
		b.onsetActive = false
		b.echoBlockedActive = true
		return BargeDecision{Action: BargeEchoSuspected, Reason: reason, OnsetTs: b.onsetStartTs}
	}
	b.pendingStartTs = now
	if b.cfg.Strategy == BargeVADOnly {
		return BargeDecision{
			Action:   BargeInterrupt,
			Reason:   "vad_only",
			OnsetTs:  b.onsetStartTs,
			SpeechMs: b.currentSpeechMs(now),
		}
	}
	return BargeDecision{
		Action:   BargeEnterPending,
		Reason:   "onset_gate",
		OnsetTs:  b.onsetStartTs,
		SpeechMs: b.currentSpeechMs(now),
	}
}

// OnASR consumes partial or final user ASR text received during Speaking or
// InterruptPending.
func (b *BargeArbiter) OnASR(text string, final, speaking, pending bool, now int64) BargeDecision {
	if !b.Enabled() || (!speaking && !pending) || !b.interruptible {
		return BargeDecision{}
	}
	// Ignore stale trailing ASR from the prior turn or speaker echo when no
	// echo-clean user speech onset is active in the current agent turn.
	if !pending && (!b.onsetActive || b.echoBlockedActive) {
		return BargeDecision{}
	}
	trimmed := strings.TrimSpace(text)
	if trimmed == "" {
		return BargeDecision{}
	}
	b.pendingText = trimmed

	// Stage 2 fast path: escape keyword overrides everything immediately.
	if IsEscapeKeyword(trimmed) {
		onset := b.onsetStartTs
		if onset == 0 {
			onset = now
		}
		return BargeDecision{
			Action:      BargeInterrupt,
			Reason:      "escape_keyword",
			OnsetTs:     onset,
			SpeechMs:    b.currentSpeechMs(now),
			Text:        trimmed,
			Confidence:  0.97,
			IntentLabel: "escape_keyword",
		}
	}

	if !pending {
		return BargeDecision{}
	}

	// If sustained speech already passed DLongMs while waiting for the first
	// ASR transcript, interrupt immediately now that real speech is confirmed.
	if !b.speechEnded && b.onsetStartTs > 0 && now-b.onsetStartTs >= b.dLongSamples {
		return BargeDecision{
			Action:   BargeInterrupt,
			Reason:   "d_long",
			OnsetTs:  b.onsetStartTs,
			SpeechMs: b.currentSpeechMs(now),
			Text:     trimmed,
		}
	}

	if b.cfg.Strategy == BargeTwoStage && !b.classifyDispatched {
		// Trigger classification when speech has ended, on final ASR, or once
		// multi-word / longer CJK speech arrives. Avoid firing on a 4-char
		// single-token partial (e.g. "Okay") while the user is still speaking.
		if final || b.speechEnded || len(strings.Fields(trimmed)) >= 2 || len([]rune(trimmed)) >= 6 {
			b.classifyDispatched = true
			return BargeDecision{
				Action:   BargeClassify,
				Reason:   "asr_update",
				OnsetTs:  b.onsetStartTs,
				SpeechMs: b.currentSpeechMs(now),
				Text:     trimmed,
			}
		}
	}
	return BargeDecision{}
}

// Tick advances timers during Speaking (onset gate) and InterruptPending
// (DVerify / DLong / false-interruption recovery).
func (b *BargeArbiter) Tick(speaking, pending bool, now int64) BargeDecision {
	if !b.Enabled() || !b.interruptible {
		return BargeDecision{}
	}
	if speaking && b.onsetActive && !b.echoBlockedActive {
		return b.checkOnsetGate(now)
	}
	if !pending {
		return BargeDecision{}
	}

	elapsed := now - b.onsetStartTs
	// 1. Sustained speech >= DLongMs -> mandatory hard interrupt once ASR has
	// confirmed real speech (when RequireTextForDLong is enabled). Continuous
	// ambient noise with zero ASR text must not kill playback; resume after
	// NoTextTimeoutMs so the agent is never stuck ducked.
	if !b.speechEnded && elapsed >= b.dLongSamples {
		if !b.cfg.RequireTextForDLong || b.pendingText != "" {
			return BargeDecision{
				Action:   BargeInterrupt,
				Reason:   "d_long",
				OnsetTs:  b.onsetStartTs,
				SpeechMs: b.currentSpeechMs(now),
				Text:     b.pendingText,
			}
		}
		if elapsed >= b.noTextTimeoutSamples {
			return BargeDecision{
				Action:      BargeResume,
				Reason:      "no_text_timeout",
				OnsetTs:     b.onsetStartTs,
				SpeechMs:    b.currentSpeechMs(now),
				IntentLabel: "noise",
			}
		}
	}

	// 2. At DVerifyMs, if still speaking and no classifier has run yet, classify
	// once (avoid retrying every 32 ms on empty text; OnASR still triggers
	// classification immediately once non-empty text arrives).
	if !b.speechEnded && elapsed >= b.dVerifySamples && !b.classifyDispatched && !b.dVerifyDispatched {
		b.classifyDispatched = true
		b.dVerifyDispatched = true
		return BargeDecision{
			Action:   BargeClassify,
			Reason:   "d_verify",
			OnsetTs:  b.onsetStartTs,
			SpeechMs: b.currentSpeechMs(now),
			Text:     b.pendingText,
		}
	}

	// 3. False-interruption recovery: speech ended with no valid ASR text and
	// silence persisted for FalseInterruptResumeMs -> resume agent playback.
	if b.speechEnded && b.pendingText == "" && now-b.speechEndTs >= b.falseResumeSamples {
		return BargeDecision{
			Action:      BargeResume,
			Reason:      "false_interrupt_timeout",
			OnsetTs:     b.onsetStartTs,
			SpeechMs:    b.currentSpeechMs(b.speechEndTs),
			IntentLabel: "noise",
		}
	}

	return BargeDecision{}
}

// OnBackchannelResult resolves an asynchronous ClassifyBackchannel response.
func (b *BargeArbiter) OnBackchannelResult(res provider.BackchannelResult, pending bool, now int64) BargeDecision {
	if !pending {
		return BargeDecision{}
	}
	if res.Err != nil {
		// Degrade conservatively: if user is still speaking past DVerify, interrupt;
		// otherwise let the false-interrupt recovery timer decide.
		if !b.speechEnded && now-b.onsetStartTs >= b.dVerifySamples {
			return BargeDecision{
				Action:   BargeInterrupt,
				Reason:   "classifier_degraded_speaking",
				OnsetTs:  b.onsetStartTs,
				SpeechMs: b.currentSpeechMs(now),
				Text:     b.pendingText,
			}
		}
		return BargeDecision{}
	}

	// Tighten backchannel suppression inside the turn start boundary so quick
	// corrections right after the agent opens are not mistakenly discarded.
	threshold := b.cfg.BCThreshold
	if b.inStartBoundary(now) {
		threshold = math.Max(threshold, 0.96)
	}

	if res.IsBackchannel {
		if res.Confidence >= threshold {
			// Never resume mid-utterance while the user is still speaking:
			// turn-initial discourse markers (e.g. "Okay, ...", "Yeah, ...",
			// "好的，...") must stay ducked until SpeechEnd, a subsequent
			// substantive ASR update, or DLongMs resolves the turn.
			if !b.speechEnded {
				if now-b.onsetStartTs >= b.dLongSamples {
					return BargeDecision{
						Action:   BargeInterrupt,
						Reason:   "d_long",
						OnsetTs:  b.onsetStartTs,
						SpeechMs: b.currentSpeechMs(now),
						Text:     b.pendingText,
					}
				}
				b.classifyDispatched = false
				return BargeDecision{}
			}
			return BargeDecision{
				Action:      BargeResume,
				Reason:      "backchannel_filtered",
				OnsetTs:     b.onsetStartTs,
				SpeechMs:    b.currentSpeechMs(now),
				Text:        b.pendingText,
				Confidence:  res.Confidence,
				IntentLabel: res.IntentLabel,
			}
		}
		// Low-confidence backchannel/noise with no ASR text yet (e.g. DVerify fired
		// before ASR returned or on an echo/ambient-noise blip): stay ducked and let
		// incoming ASR, DLongMs, or false_interrupt_timeout resolve cleanly.
		if b.pendingText == "" {
			b.classifyDispatched = false
			return BargeDecision{}
		}
	}

	return BargeDecision{
		Action:      BargeInterrupt,
		Reason:      "classifier_interrupt",
		OnsetTs:     b.onsetStartTs,
		SpeechMs:    b.currentSpeechMs(now),
		Text:        b.pendingText,
		Confidence:  res.Confidence,
		IntentLabel: res.IntentLabel,
	}
}

func (b *BargeArbiter) currentSpeechMs(now int64) uint32 {
	if b.onsetStartTs <= 0 || now <= b.onsetStartTs {
		return 0
	}
	end := now
	if b.speechEnded && b.speechEndTs > b.onsetStartTs && b.speechEndTs < end {
		end = b.speechEndTs
	}
	return uint32(math.Round(clock.SamplesToMs(end - b.onsetStartTs)))
}

// ---- Bilingual Escape Keywords & Local Backchannel Fallback ----------------

var escapeZH = []string{
	"等一下", "等等", "等会", "停一下", "停", "别说了", "不对", "不是", "错了", "重新说", "转人工", "先别说",
}

var escapeEN = []string{
	"wait", "stop", "hold on", "hang on", "no", "actually", "cancel", "excuse me", "never mind",
}

var backchannelZH = map[string]struct{}{
	"嗯": {}, "嗯嗯": {}, "嗯哼": {}, "哦": {}, "哦哦": {}, "噢": {},
	"好": {}, "好的": {}, "行": {}, "对": {}, "对对": {}, "对的": {},
	"是的": {}, "是": {}, "明白": {}, "明白了": {}, "了解": {}, "知道了": {},
	"收到": {}, "没问题": {}, "可以": {}, "好好好": {}, "哈哈": {}, "呵呵": {},
}

var backchannelEN = map[string]struct{}{
	"uh-huh": {}, "uh huh": {}, "uhhuh": {}, "mm-hmm": {}, "mm hmm": {}, "mmhmm": {}, "mhmm": {}, "mhm": {}, "hmm": {}, "hm": {}, "aha": {}, "uh": {},
	"yeah": {}, "yea": {}, "yep": {}, "yes": {}, "ok": {}, "okay": {}, "right": {}, "sure": {},
	"got it": {}, "i see": {}, "alright": {}, "all right": {}, "cool": {}, "nice": {}, "great": {}, "makes sense": {}, "true": {}, "wow": {},
}

func normalizeBargeText(s string) (spaced, compact string) {
	var b strings.Builder
	var c strings.Builder
	lastSpace := true
	lastCJK := false
	for _, r := range strings.ToLower(strings.TrimSpace(s)) {
		if unicode.IsLetter(r) || unicode.IsNumber(r) || r == '-' || r == '\'' {
			cjk := isCJK(r)
			// Separate adjacent CJK and Latin/ASCII tokens in spaced output so
			// code-switched utterances without whitespace (e.g. "嗯ok", "wait一下")
			// tokenize cleanly while compact keeps them contiguous for CJK matching.
			if !lastSpace && cjk != lastCJK {
				b.WriteByte(' ')
			}
			b.WriteRune(r)
			c.WriteRune(r)
			lastSpace = false
			lastCJK = cjk
		} else if !lastSpace {
			b.WriteByte(' ')
			lastSpace = true
		}
	}
	return strings.TrimSpace(b.String()), c.String()
}

// isBackchannelSequence reports whether words is a short (1-3 unit) sequence of
// ZH and/or EN backchannel tokens (including 2-word EN phrases like "got it").
func isBackchannelSequence(words []string) bool {
	if len(words) == 0 || len(words) > 4 {
		return false
	}
	units := 0
	for i := 0; i < len(words); {
		if i+1 < len(words) {
			if _, ok := backchannelEN[words[i]+" "+words[i+1]]; ok {
				units++
				i += 2
				continue
			}
		}
		if _, ok := backchannelEN[words[i]]; ok {
			units++
			i++
			continue
		}
		if _, ok := backchannelZH[words[i]]; ok {
			units++
			i++
			continue
		}
		return false
	}
	return units >= 1 && units <= 3
}

// IsEscapeKeyword reports whether text contains a high-priority bilingual
// interruption/correction keyword.
func IsEscapeKeyword(text string) bool {
	spaced, compact := normalizeBargeText(text)
	if compact == "" {
		return false
	}
	for _, kw := range escapeZH {
		if strings.Contains(compact, kw) {
			return true
		}
	}
	words := strings.Fields(spaced)
	for _, kw := range escapeEN {
		if strings.Contains(kw, " ") {
			if strings.Contains(spaced, kw) {
				return true
			}
			continue
		}
		for _, w := range words {
			if w == kw {
				return true
			}
		}
	}
	return false
}

// ClassifyLocal provides a zero-latency in-process bilingual backchannel
// classifier mirroring inference-worker's HeuristicBackchannelClassifier.
func ClassifyLocal(text string, speechMs uint32) provider.BackchannelResult {
	spaced, compact := normalizeBargeText(text)
	if IsEscapeKeyword(text) {
		return provider.BackchannelResult{
			IsBackchannel: false,
			Confidence:    0.97,
			IntentLabel:   "escape_keyword",
			ModelVersion:  "local-bc-v1",
		}
	}
	if compact != "" {
		if _, ok := backchannelZH[compact]; ok {
			conf := 0.93
			if speechMs > 900 {
				conf = 0.72
			}
			return provider.BackchannelResult{
				IsBackchannel: true,
				Confidence:    conf,
				IntentLabel:   "backchannel",
				ModelVersion:  "local-bc-v1",
			}
		}
		if _, ok := backchannelEN[spaced]; ok {
			conf := 0.93
			if speechMs > 900 {
				conf = 0.72
			}
			return provider.BackchannelResult{
				IsBackchannel: true,
				Confidence:    conf,
				IntentLabel:   "backchannel",
				ModelVersion:  "local-bc-v1",
			}
		}
		words := strings.Fields(spaced)
		if speechMs <= 900 && isBackchannelSequence(words) {
			return provider.BackchannelResult{
				IsBackchannel: true,
				Confidence:    0.88,
				IntentLabel:   "backchannel",
				ModelVersion:  "local-bc-v1",
			}
		}
	}
	if compact == "" {
		if speechMs <= 350 {
			return provider.BackchannelResult{
				IsBackchannel: true,
				Confidence:    0.82,
				IntentLabel:   "noise",
				ModelVersion:  "local-bc-v1",
			}
		}
		if speechMs <= 550 {
			return provider.BackchannelResult{
				IsBackchannel: true,
				Confidence:    0.65,
				IntentLabel:   "short_vocal",
				ModelVersion:  "local-bc-v1",
			}
		}
		return provider.BackchannelResult{
			IsBackchannel: false,
			Confidence:    0.78,
			IntentLabel:   "interruption",
			ModelVersion:  "local-bc-v1",
		}
	}
	return provider.BackchannelResult{
		IsBackchannel: false,
		Confidence:    0.90,
		IntentLabel:   "interruption",
		ModelVersion:  "local-bc-v1",
	}
}
