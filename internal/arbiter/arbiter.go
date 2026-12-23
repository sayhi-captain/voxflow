// Package arbiter holds the endpointing (Layer 1) policies. Phase 0 provides
// the fixed-silence baseline (design 4.4 arm `fixed`); live calls can layer
// strategy-driven dynamic silence adjustments (local lexical rules in Phase 0+,
// probability-driven W(p) via dynamic_prob in Phase 1) behind the same Endpoint seam.
package arbiter

import (
	"math"
	"strings"
	"unicode"
)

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

// TextAware is an optional interface implemented by Endpoint policies that
// adjust their silence window using partial/final ASR text.
type TextAware interface {
	OnText(text string)
}

// ProbAware is an optional interface implemented by Endpoint policies that
// compute their silence window W(p) from an asynchronous EOU probability
// prediction (Phase 1 dynamic_prob arm).
type ProbAware interface {
	OnEOUProb(p float64, turnID uint64, atSamples int64)
}

// SignalSnapshot summarizes the policy's current endpointing classification
// and active silence window for low-frequency control-plane telemetry.
type SignalSnapshot struct {
	TurnKind      string
	DigitMode     bool
	WindowSamples int64
}

// SignalObserver is an optional interface implemented by Endpoint policies
// that expose their current classification state without extra computation.
type SignalObserver interface {
	Signals() SignalSnapshot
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

// OnSpeechStart implements Endpoint.
func (f *Fixed) OnSpeechStart(int64) {
	f.speech = true
	f.armed = false
}

// OnSpeechEnd implements Endpoint.
func (f *Fixed) OnSpeechEnd(ts int64) {
	f.speech = false
	f.armed = true
	f.endTs = ts
}

// Tick implements Endpoint.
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

// Signals implements SignalObserver.
func (f *Fixed) Signals() SignalSnapshot {
	return SignalSnapshot{TurnKind: TurnNeutral.String(), WindowSamples: f.window}
}

// Dynamic wraps a baseline silence window (e.g. 750 ms) with a pluggable
// TurnClassifier strategy:
//   - TurnHesitation relaxes the window to hesitationWindow (e.g. 1200 ms).
//   - TurnTerminal tightens the window to terminalWindow (e.g. 450 ms).
type Dynamic struct {
	baseWindow       int64
	hesitationWindow int64
	terminalWindow   int64
	classifier       TurnClassifier

	speech   bool
	armed    bool
	endTs    int64
	text     string
	lastKind TurnKind
}

// NewDynamic constructs a Dynamic endpoint policy using the default local
// LexicalClassifier strategy.
func NewDynamic(baseSamples, hesitationSamples, terminalSamples int64) *Dynamic {
	return NewDynamicWithClassifier(baseSamples, hesitationSamples, terminalSamples, NewLexicalClassifier(LexicalConfig{}))
}

// NewDynamicWithClassifier constructs a Dynamic endpoint policy backed by clf.
func NewDynamicWithClassifier(baseSamples, hesitationSamples, terminalSamples int64, clf TurnClassifier) *Dynamic {
	if hesitationSamples < baseSamples {
		hesitationSamples = baseSamples
	}
	if terminalSamples <= 0 || terminalSamples > baseSamples {
		terminalSamples = baseSamples
	}
	if clf == nil {
		clf = NewLexicalClassifier(LexicalConfig{})
	}
	return &Dynamic{
		baseWindow:       baseSamples,
		hesitationWindow: hesitationSamples,
		terminalWindow:   terminalSamples,
		classifier:       clf,
	}
}

// OnSpeechStart implements Endpoint.
func (d *Dynamic) OnSpeechStart(int64) {
	d.speech = true
	d.armed = false
}

// OnSpeechEnd implements Endpoint.
func (d *Dynamic) OnSpeechEnd(ts int64) {
	d.speech = false
	d.armed = true
	d.endTs = ts
}

// OnText updates the latest candidate transcript for the current turn.
func (d *Dynamic) OnText(text string) {
	d.text = text
	d.lastKind, _ = d.classifier.Classify(text)
}

func (d *Dynamic) activeWindow() int64 {
	switch d.lastKind {
	case TurnTerminal:
		return d.terminalWindow
	case TurnHesitation:
		return d.hesitationWindow
	default:
		return d.baseWindow
	}
}

// Signals implements SignalObserver.
func (d *Dynamic) Signals() SignalSnapshot {
	return SignalSnapshot{
		TurnKind:      d.lastKind.String(),
		WindowSamples: d.activeWindow(),
	}
}

// Tick implements Endpoint.
func (d *Dynamic) Tick(now int64) Decision {
	if !d.armed || d.speech {
		return Decision{}
	}
	sil := now - d.endTs
	if sil < d.activeWindow() {
		return Decision{}
	}
	d.armed = false
	d.text = ""
	d.lastKind = TurnNeutral
	return Decision{Commit: true, SpeechEndTs: d.endTs, SilenceSamples: sil}
}

// DynamicProbConfig parameterizes the Phase 1 dynamic_prob endpoint policy.
type DynamicProbConfig struct {
	// FallbackSamples is used before a prediction arrives or if prediction degrades.
	FallbackSamples int64
	// WMinSamples is the shortest silence window (when p >= PHi).
	WMinSamples int64
	// WMaxSamples is the longest silence window (when p <= PLo) for normal turns.
	WMaxSamples int64
	// WMaxDigitSamples extends WMax during digit/code/phone-number dictation
	// (design Appendix B w_max_digit_ms, default 2500 ms).
	WMaxDigitSamples int64
	// TerminalSamples caps the silence window when Classifier marks the
	// utterance as TurnTerminal (e.g. short farewells where audio-only EOU
	// confidence is low). Disabled when <= 0 or Classifier is nil.
	TerminalSamples int64
	// PHi and PLo bound the linear mapping from EOU probability p to W(p).
	PHi float64
	PLo float64
	// Classifier is an optional pluggable TurnClassifier seam (lexical rules
	// in Phase 1; replaceable by a local or remote model classifier without
	// changing DynamicProb).
	Classifier TurnClassifier
}

// strongTerminalConfidence is the minimum TurnClassifier confidence required
// to cap a low-probability model EOU prediction (p < PLo) at TerminalSamples.
// Explicit terminal phrases (0.9-1.0) and dedicated model classifiers qualify;
// weak punctuation-only heuristics (0.85, e.g. trailing "?") do not override
// a neural EOU model that predicts the user has not finished speaking.
const strongTerminalConfidence = 0.9

// DynamicProb maps asynchronous EOU probability predictions p to a silence
// window W(p) in [WMinSamples, WMaxSamples] (or up to WMaxDigitSamples during
// digit dictation). W(p) is computed when OnEOUProb arrives (or when text
// classification changes after a prediction) rather than recomputed on every
// 32 ms Tick.
type DynamicProb struct {
	cfg    DynamicProbConfig
	window int64

	speech       bool
	armed        bool
	endTs        int64
	hasProb      bool
	probTurn     uint64
	probAt       int64
	lastProb     float64
	digitMode    bool
	terminalMode bool
	terminalConf float64
	lastKind     TurnKind
}

var (
	_ Endpoint       = (*DynamicProb)(nil)
	_ ProbAware      = (*DynamicProb)(nil)
	_ TextAware      = (*DynamicProb)(nil)
	_ SignalObserver = (*DynamicProb)(nil)
)

// NewDynamicProb constructs a DynamicProb policy with validated defaults.
func NewDynamicProb(cfg DynamicProbConfig) *DynamicProb {
	if cfg.FallbackSamples <= 0 {
		cfg.FallbackSamples = 8000 // 500 ms @ 16 kHz
	}
	if cfg.WMinSamples <= 0 {
		cfg.WMinSamples = 3200 // 200 ms @ 16 kHz
	}
	if cfg.WMaxSamples <= 0 {
		cfg.WMaxSamples = 24000 // 1500 ms @ 16 kHz
	}
	if cfg.WMaxSamples < cfg.WMinSamples {
		cfg.WMaxSamples = cfg.WMinSamples
	}
	if cfg.WMaxDigitSamples <= 0 {
		cfg.WMaxDigitSamples = 40000 // 2500 ms @ 16 kHz
	}
	if cfg.WMaxDigitSamples < cfg.WMaxSamples {
		cfg.WMaxDigitSamples = cfg.WMaxSamples
	}
	if cfg.TerminalSamples > 0 && cfg.TerminalSamples < cfg.WMinSamples {
		cfg.TerminalSamples = cfg.WMinSamples
	}
	if cfg.PHi <= 0 || cfg.PHi > 1 {
		cfg.PHi = 0.8
	}
	if cfg.PLo < 0 || cfg.PLo >= cfg.PHi {
		cfg.PLo = 0.3
		if cfg.PLo >= cfg.PHi {
			cfg.PLo = cfg.PHi / 2
		}
	}
	return &DynamicProb{
		cfg:    cfg,
		window: cfg.FallbackSamples,
	}
}

// OnSpeechStart implements Endpoint.
func (d *DynamicProb) OnSpeechStart(int64) {
	d.speech = true
	d.armed = false
	d.hasProb = false
	d.window = d.fallbackWindow()
}

// OnSpeechEnd implements Endpoint.
func (d *DynamicProb) OnSpeechEnd(ts int64) {
	d.speech = false
	d.armed = true
	d.endTs = ts
	d.hasProb = false
	d.window = d.fallbackWindow()
}

// OnText tracks digit/code dictation (extending WMax to WMaxDigitSamples) and
// terminal turn classification (capping the silence window at TerminalSamples
// via the pluggable TurnClassifier seam).
func (d *DynamicProb) OnText(text string) {
	nextDigit := isDigitDictation(text)
	nextKind := TurnNeutral
	nextConf := 0.0
	if d.cfg.Classifier != nil {
		nextKind, nextConf = d.cfg.Classifier.Classify(text)
	}
	nextTerminal := !nextDigit && d.cfg.TerminalSamples > 0 && nextKind == TurnTerminal
	if !nextTerminal {
		nextConf = 0
	}
	d.lastKind = nextKind
	if nextDigit == d.digitMode && nextTerminal == d.terminalMode && nextConf == d.terminalConf {
		return
	}
	d.digitMode = nextDigit
	d.terminalMode = nextTerminal
	d.terminalConf = nextConf
	if d.armed && !d.speech {
		if d.hasProb {
			d.window = d.windowForProb(d.lastProb)
		} else {
			d.window = d.fallbackWindow()
		}
	}
}

// OnEOUProb updates the cached silence window W(p) when a TurnPredictor
// result arrives. Stale predictions (older turn or earlier sample clock within
// the same turn) and non-finite probabilities are ignored.
func (d *DynamicProb) OnEOUProb(p float64, turnID uint64, atSamples int64) {
	if math.IsNaN(p) || math.IsInf(p, 0) {
		return
	}
	if !d.armed || d.speech {
		return
	}
	if d.hasProb && (turnID < d.probTurn || (turnID == d.probTurn && atSamples < d.probAt)) {
		return
	}
	d.lastProb = p
	d.window = d.windowForProb(p)
	d.hasProb = true
	d.probTurn = turnID
	d.probAt = atSamples
}

// Window returns the currently active silence window in samples.
func (d *DynamicProb) Window() int64 { return d.window }

// WMaxSamples returns the configured maximum silence window in samples.
func (d *DynamicProb) WMaxSamples() int64 { return d.cfg.WMaxSamples }

// SetWMaxSamples updates the maximum silence window in samples for per-session adaptation.
func (d *DynamicProb) SetWMaxSamples(samples int64) {
	if samples < d.cfg.WMinSamples {
		samples = d.cfg.WMinSamples
	}
	d.cfg.WMaxSamples = samples
	if d.cfg.WMaxDigitSamples < samples {
		d.cfg.WMaxDigitSamples = samples
	}
	if d.armed && !d.speech && d.hasProb {
		d.window = d.windowForProb(d.lastProb)
	}
}

// Signals implements SignalObserver.
func (d *DynamicProb) Signals() SignalSnapshot {
	return SignalSnapshot{
		TurnKind:      d.lastKind.String(),
		DigitMode:     d.digitMode,
		WindowSamples: d.window,
	}
}

func (d *DynamicProb) fallbackWindow() int64 {
	w := d.cfg.FallbackSamples
	if d.terminalMode && d.cfg.TerminalSamples > 0 && w > d.cfg.TerminalSamples {
		return d.cfg.TerminalSamples
	}
	return w
}

func (d *DynamicProb) terminalCapApplies(p float64) bool {
	if !d.terminalMode || d.cfg.TerminalSamples <= 0 {
		return false
	}
	return d.terminalConf >= strongTerminalConfidence || p >= d.cfg.PLo
}

func (d *DynamicProb) windowForProb(p float64) int64 {
	var w int64
	if p >= d.cfg.PHi {
		w = d.cfg.WMinSamples
	} else {
		wMax := d.cfg.WMaxSamples
		if d.digitMode {
			wMax = d.cfg.WMaxDigitSamples
		}
		if p <= d.cfg.PLo {
			w = wMax
		} else {
			ratio := (p - d.cfg.PLo) / (d.cfg.PHi - d.cfg.PLo)
			span := float64(wMax - d.cfg.WMinSamples)
			w = wMax - int64(math.Round(ratio*span))
		}
	}
	if d.terminalCapApplies(p) && w > d.cfg.TerminalSamples {
		return d.cfg.TerminalSamples
	}
	return w
}

// Tick implements Endpoint.
func (d *DynamicProb) Tick(now int64) Decision {
	if !d.armed || d.speech {
		return Decision{}
	}
	sil := now - d.endTs
	if sil < d.window {
		return Decision{}
	}
	d.armed = false
	d.hasProb = false
	d.digitMode = false
	d.terminalMode = false
	d.terminalConf = 0
	d.lastKind = TurnNeutral
	return Decision{Commit: true, SpeechEndTs: d.endTs, SilenceSamples: sil}
}

// isDigitDictation detects active numeric-sequence dictation (phone numbers,
// OTP codes, IDs) in any Unicode script via trailing digit density, without
// hardcoded language keywords.
func isDigitDictation(text string) bool {
	norm := normalizeText(text)
	if norm == "" {
		return false
	}
	runes := []rune(norm)
	trailingDigits := 0
	for i := len(runes) - 1; i >= 0; i-- {
		r := runes[i]
		if r == ' ' {
			continue
		}
		if unicode.IsDigit(r) {
			trailingDigits++
			if trailingDigits >= 2 {
				return true
			}
		} else {
			break
		}
	}
	return false
}

func normalizeText(s string) string {
	var b strings.Builder
	b.Grow(len(s))
	lastSpace := true
	for _, r := range strings.ToLower(strings.TrimSpace(s)) {
		if unicode.IsLetter(r) || unicode.IsDigit(r) {
			b.WriteRune(r)
			lastSpace = false
		} else if unicode.IsSpace(r) || unicode.IsPunct(r) {
			if !lastSpace {
				b.WriteByte(' ')
				lastSpace = true
			}
		}
	}
	return strings.TrimSpace(b.String())
}
