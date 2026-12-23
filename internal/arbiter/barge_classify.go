package arbiter

import (
	"strings"
	"unicode"

	"github.com/sayhi-captain/voxflow/internal/lang"
	"github.com/sayhi-captain/voxflow/internal/provider"
)

// ---- Language-Agnostic Acoustic + Structural Backchannel Classifier --------

func normalizeBargeText(s string) (spaced, compact string) {
	var b strings.Builder
	var c strings.Builder
	lastSpace := true
	lastCompact := false
	for _, r := range strings.ToLower(strings.TrimSpace(s)) {
		if unicode.IsLetter(r) || unicode.IsNumber(r) || r == '-' || r == '\'' {
			comp := lang.IsCompactScript(r)
			// Separate adjacent compact-script (Han/Kana/Hangul/Thai) and
			// space-delimited tokens so code-switched utterances tokenize cleanly.
			if !lastSpace && comp != lastCompact {
				b.WriteByte(' ')
			}
			b.WriteRune(r)
			c.WriteRune(r)
			lastSpace = false
			lastCompact = comp
		} else if !lastSpace {
			b.WriteByte(' ')
			lastSpace = true
		}
	}
	return strings.TrimSpace(b.String()), c.String()
}

// hasActiveInterruptPunctuation reports whether raw text ends with a universal
// question or exclamation mark indicating active floor-taking.
func hasActiveInterruptPunctuation(raw string) bool {
	s := strings.TrimSpace(raw)
	if s == "" {
		return false
	}
	for _, suf := range []string{"?", "？", "؟", "!", "！"} {
		if strings.HasSuffix(s, suf) {
			return true
		}
	}
	return false
}

// measureUtteranceUnits estimates universal phonetic/lexical complexity across
// any Unicode script without language-specific dictionaries:
//   - space-delimited words count as 1 unit each (words > 8 runes count as 2)
//   - compact-script runs (Han/Kana/Hangul/Thai) count as ceil(runes/2) units
func measureUtteranceUnits(spaced string) (units int, compactRunes int, totalRunes int) {
	for _, field := range strings.Fields(spaced) {
		runes := []rune(field)
		n := len(runes)
		if n == 0 {
			continue
		}
		totalRunes += n
		if lang.IsCompactScript(runes[0]) {
			compactRunes += n
			units += (n + 1) / 2
		} else {
			if n > 8 {
				units += 2
			} else {
				units++
			}
		}
	}
	return units, compactRunes, totalRunes
}

// isBriefSingleUnitPartial reports whether a partial transcript is still short
// enough (1–2 brief phonetic units, no active punctuation) to be a passive
// backchannel or the start of a longer utterance, so Stage 2 holds off until
// SpeechEnd, Final ASR, or DVerifyMs.
func isBriefSingleUnitPartial(text string) bool {
	if hasActiveInterruptPunctuation(text) {
		return false
	}
	spaced, compact := normalizeBargeText(text)
	if compact == "" {
		return true
	}
	units, compactRunes, totalRunes := measureUtteranceUnits(spaced)
	return units <= 1 && compactRunes <= 2 && totalRunes <= 6
}

// ClassifyLocal provides a zero-latency, language-agnostic in-process
// backchannel vs. interruption classifier using universal acoustic duration
// and Unicode structural complexity (no hardcoded language word lists).
// For full semantic disambiguation of short single-word commands (e.g. "stop"
// vs "okay"), attach a multilingual ONNX model via inference-worker or an
// optional EscapeMatcher on BargeConfig.
func ClassifyLocal(text string, speechMs uint32) provider.BackchannelResult {
	spaced, compact := normalizeBargeText(text)
	if compact == "" {
		if speechMs <= 350 {
			return provider.BackchannelResult{
				IsBackchannel: true,
				Confidence:    0.82,
				IntentLabel:   "noise",
				ModelVersion:  "local-bc-universal-v2",
			}
		}
		if speechMs <= 550 {
			return provider.BackchannelResult{
				IsBackchannel: true,
				Confidence:    0.65,
				IntentLabel:   "short_vocal",
				ModelVersion:  "local-bc-universal-v2",
			}
		}
		return provider.BackchannelResult{
			IsBackchannel: false,
			Confidence:    0.78,
			IntentLabel:   "interruption",
			ModelVersion:  "local-bc-universal-v2",
		}
	}

	if hasActiveInterruptPunctuation(text) {
		return provider.BackchannelResult{
			IsBackchannel: false,
			Confidence:    0.92,
			IntentLabel:   "interruption",
			ModelVersion:  "local-bc-universal-v2",
		}
	}

	units, compactRunes, totalRunes := measureUtteranceUnits(spaced)
	// Cross-linguistically, passive backchannels are brief, low-density
	// continuers (<= 2 short units, or <= 3 very short units spoken in <= 400 ms,
	// with <= 4 compact runes and <= 10 total runes) without taking the floor.
	isBrief := compactRunes <= 4 && totalRunes <= 10 && (units <= 2 || (units <= 3 && speechMs <= 400))
	if isBrief && speechMs <= 650 {
		conf := 0.88
		if units == 1 && speechMs <= 450 {
			conf = 0.92
		} else if speechMs > 500 {
			conf = 0.80
		}
		return provider.BackchannelResult{
			IsBackchannel: true,
			Confidence:    conf,
			IntentLabel:   "backchannel",
			ModelVersion:  "local-bc-universal-v2",
		}
	}
	if isBrief && speechMs <= 850 {
		return provider.BackchannelResult{
			IsBackchannel: true,
			Confidence:    0.68,
			IntentLabel:   "backchannel",
			ModelVersion:  "local-bc-universal-v2",
		}
	}
	return provider.BackchannelResult{
		IsBackchannel: false,
		Confidence:    0.90,
		IntentLabel:   "interruption",
		ModelVersion:  "local-bc-universal-v2",
	}
}

type escapePhrase struct {
	needle    string
	isCompact bool
}

func (p escapePhrase) matches(padded, compact string) bool {
	if p.isCompact {
		return strings.Contains(compact, p.needle)
	}
	return strings.Contains(padded, p.needle)
}

func compileEscapePhrases(phrases []string) []escapePhrase {
	var list []escapePhrase
	for _, raw := range phrases {
		sp, cp := normalizeBargeText(raw)
		if cp == "" {
			continue
		}
		if strings.IndexFunc(cp, lang.IsCompactScript) >= 0 {
			list = append(list, escapePhrase{needle: cp, isCompact: true})
		} else {
			list = append(list, escapePhrase{needle: " " + sp + " ", isCompact: false})
		}
	}
	return list
}

func matchEscapePhrases(list []escapePhrase, text string) bool {
	spaced, compact := normalizeBargeText(text)
	if compact == "" {
		return false
	}
	padded := " " + spaced + " "
	for _, p := range list {
		if p.matches(padded, compact) {
			return true
		}
	}
	return false
}

// NewEscapePhraseMatcher builds a boundary-aware EscapeMatcher from a list of
// caller-supplied phrases. Space-delimited phrases require whole-token boundary
// matching (so "no" never matches "know" or "nothing"), while compact-script
// phrases (Han/Kana/Hangul/Thai) match against normalized compact runs.
func NewEscapePhraseMatcher(phrases []string) func(string) bool {
	list := compileEscapePhrases(phrases)
	if len(list) == 0 {
		return nil
	}
	return func(text string) bool {
		return matchEscapePhrases(list, text)
	}
}
