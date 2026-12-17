// Package arbiter holds the endpointing (Layer 1) policies. Phase 0 provides
// the fixed-silence baseline (design 4.4 arm `fixed`); live calls can layer
// strategy-driven dynamic silence adjustments (local lexical rules today,
// Smart Turn model worker in Phase 1) behind the same Endpoint seam.
package arbiter

import (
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

// Dynamic wraps a baseline silence window (e.g. 750 ms) with a pluggable
// TurnClassifier strategy:
//   - TurnHesitation relaxes the window to hesitationWindow (e.g. 1200 ms).
//   - TurnTerminal tightens the window to terminalWindow (e.g. 450 ms).
type Dynamic struct {
	baseWindow       int64
	hesitationWindow int64
	terminalWindow   int64
	classifier       TurnClassifier

	speech bool
	armed  bool
	endTs  int64
	text   string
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

func (d *Dynamic) OnSpeechStart(int64) {
	d.speech = true
	d.armed = false
}

func (d *Dynamic) OnSpeechEnd(ts int64) {
	d.speech = false
	d.armed = true
	d.endTs = ts
}

// OnText updates the latest candidate transcript for the current turn.
func (d *Dynamic) OnText(text string) {
	d.text = text
}

func (d *Dynamic) activeWindow() int64 {
	kind, _ := d.classifier.Classify(d.text)
	switch kind {
	case TurnTerminal:
		return d.terminalWindow
	case TurnHesitation:
		return d.hesitationWindow
	default:
		return d.baseWindow
	}
}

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
	return Decision{Commit: true, SpeechEndTs: d.endTs, SilenceSamples: sil}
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
