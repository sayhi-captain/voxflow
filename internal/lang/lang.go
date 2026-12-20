// Package lang provides universal, table-driven Unicode script detection and
// BCP-47 normalization shared across endpointing, chunking, session language
// tracking, and TTS adapters.
package lang

import (
	"strings"
	"unicode"
)

type scriptRule struct {
	tables      []*unicode.RangeTable
	defaultTag  string
	allowedTags []string
	// requiresExclusive disables Latin-competition check when present (e.g.
	// Kana uniquely identifies Japanese even with embedded Romaji/English).
	alwaysWins bool
	// deferred handles Han separately so Kana/Hangul take priority and mixed
	// Han+Latin code-switching compares visual density (1 Han ~= 3 Latin chars).
	han bool
}

// nonLatinScriptRules is the single declarative source of truth for both
// Unicode script detection and non-Latin BCP-47 tag contradiction checks.
var nonLatinScriptRules = []scriptRule{
	{tables: []*unicode.RangeTable{unicode.Hiragana, unicode.Katakana}, defaultTag: "ja", allowedTags: []string{"ja"}, alwaysWins: true},
	{tables: []*unicode.RangeTable{unicode.Hangul}, defaultTag: "ko", allowedTags: []string{"ko"}, alwaysWins: true},
	{tables: []*unicode.RangeTable{unicode.Thai}, defaultTag: "th", allowedTags: []string{"th", "lo"}},
	{tables: []*unicode.RangeTable{unicode.Hebrew}, defaultTag: "he", allowedTags: []string{"he", "yi"}},
	{tables: []*unicode.RangeTable{unicode.Greek}, defaultTag: "el", allowedTags: []string{"el"}},
	{tables: []*unicode.RangeTable{unicode.Arabic}, defaultTag: "ar", allowedTags: []string{"ar", "fa", "ur", "ps"}},
	{tables: []*unicode.RangeTable{unicode.Cyrillic}, defaultTag: "ru", allowedTags: []string{"ru", "uk", "bg", "sr", "be", "mk", "kk"}},
	{tables: []*unicode.RangeTable{unicode.Devanagari}, defaultTag: "hi", allowedTags: []string{"hi", "mr", "ne", "sa"}},
	{tables: []*unicode.RangeTable{unicode.Bengali}, defaultTag: "bn", allowedTags: []string{"bn", "as"}},
	{tables: []*unicode.RangeTable{unicode.Tamil}, defaultTag: "ta", allowedTags: []string{"ta"}},
	{tables: []*unicode.RangeTable{unicode.Telugu}, defaultTag: "te", allowedTags: []string{"te"}},
	{tables: []*unicode.RangeTable{unicode.Georgian}, defaultTag: "ka", allowedTags: []string{"ka"}},
	{tables: []*unicode.RangeTable{unicode.Armenian}, defaultTag: "hy", allowedTags: []string{"hy"}},
	{tables: []*unicode.RangeTable{unicode.Ethiopic}, defaultTag: "am", allowedTags: []string{"am", "ti"}},
	{tables: []*unicode.RangeTable{unicode.Han}, defaultTag: "zh", allowedTags: []string{"zh", "yue"}, han: true},
}

var (
	nonLatinTags  map[string]struct{}
	compactTables = []*unicode.RangeTable{
		unicode.Han,
		unicode.Hiragana,
		unicode.Katakana,
		unicode.Hangul,
		unicode.Thai,
		unicode.Lao,
		unicode.Myanmar,
		unicode.Khmer,
	}
)

func init() {
	nonLatinTags = make(map[string]struct{}, 32)
	for _, r := range nonLatinScriptRules {
		for _, tag := range r.allowedTags {
			nonLatinTags[tag] = struct{}{}
		}
	}
}

// BaseTag normalizes a BCP-47 tag (accepting '-' or '_') to its lowercase
// primary language subtag (e.g. "zh-CN" -> "zh", "pt_BR" -> "pt"). It returns
// "" for empty strings, "multi", or comma-separated language lists.
func BaseTag(bcp47 string) string {
	s := strings.ToLower(strings.TrimSpace(bcp47))
	if s == "" || s == "multi" || strings.Contains(s, ",") {
		return ""
	}
	if i := strings.IndexAny(s, "-_"); i > 0 {
		return s[:i]
	}
	return s
}

// IsCompactScript reports whether r belongs to a non-space-delimited or
// visually dense script (CJK, Thai, Lao, Myanmar, Khmer).
func IsCompactScript(r rune) bool {
	return unicode.In(r, compactTables...)
}

// ContainsCompactScript reports whether s contains any compact-script rune.
func ContainsCompactScript(s string) bool {
	for _, r := range s {
		if IsCompactScript(r) {
			return true
		}
	}
	return false
}

// ResolveTurnLanguage combines an ASR-reported language tag with declarative
// Unicode script sanity checks. ASR tags whose script physically contradicts
// the transcript (e.g. "zh" on pure-Latin text) are rejected, while compatible
// Latin-script ASR tags (es/fr/de/pt/it/nl/id/tr/vi/...) are preserved.
func ResolveTurnLanguage(asrLang, text string) string {
	counts := make([]int, len(nonLatinScriptRules))
	hanIdx := -1
	latinCount := 0

	for _, r := range text {
		matched := false
		for i := range nonLatinScriptRules {
			if nonLatinScriptRules[i].han {
				hanIdx = i
			}
			if unicode.In(r, nonLatinScriptRules[i].tables...) {
				counts[i]++
				matched = true
				break
			}
		}
		if !matched && unicode.Is(unicode.Latin, r) {
			latinCount++
		}
	}

	asr := strings.TrimSpace(asrLang)
	if strings.EqualFold(asr, "multi") {
		asr = ""
	}
	base := BaseTag(asr)

	// Priority rules (Kana/Hangul win unambiguously even when mixed with Han or Latin).
	for i, rule := range nonLatinScriptRules {
		if rule.alwaysWins && counts[i] > 0 {
			return rule.defaultTag
		}
	}
	// General non-Latin scripts win when at least as frequent as Latin runes.
	for i, rule := range nonLatinScriptRules {
		if rule.alwaysWins || rule.han {
			continue
		}
		if counts[i] > 0 && counts[i] >= latinCount {
			if containsTag(rule.allowedTags, base) && asr != "" {
				return asr
			}
			return rule.defaultTag
		}
	}

	hanCount := 0
	if hanIdx >= 0 {
		hanCount = counts[hanIdx]
	}
	if hanCount > 0 && latinCount == 0 {
		return "zh"
	}
	// Pure Latin text: preserve compatible Latin-script ASR tags; reject non-Latin ones.
	if latinCount > 0 && hanCount == 0 {
		if IsNonLatinTag(base) {
			return ""
		}
		return asr
	}
	// Mixed Han + Latin code-switching: pick dominant script (1 Han ~= 3 Latin chars).
	if hanCount > 0 && latinCount > 0 {
		if hanCount*3 >= latinCount {
			return "zh"
		}
		if base != "" && !IsNonLatinTag(base) {
			return asr
		}
		return ""
	}
	return asr
}

// IsNonLatinTag reports whether base is a primary tag associated with any
// non-Latin script rule in this package.
func IsNonLatinTag(base string) bool {
	if base == "" {
		return false
	}
	_, ok := nonLatinTags[strings.ToLower(strings.TrimSpace(base))]
	return ok
}

func containsTag(tags []string, want string) bool {
	if want == "" {
		return false
	}
	for _, t := range tags {
		if t == want {
			return true
		}
	}
	return false
}
