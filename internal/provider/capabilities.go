package provider

import (
	"math"
	"strings"
)

// ModelCap declares a single vendor model's language coverage, endpoint,
// default voice, and relative unit cost for capability-driven selection.
// CostPerUnit uses vendor-comparable units within a modality (TTS: USD per 1k
// characters; ASR: USD per minute). Zero means unspecified.
type ModelCap struct {
	Model        string            // default wire model id (or voice-model string)
	Family       string            // optional family tag (e.g. "aura-1", "aura-2", "flux", "nova-3")
	Endpoint     string            // optional endpoint override (e.g. wss://.../v2/speak)
	DefaultVoice string            // optional default voice id
	Languages    []string          // BCP-47 base tags; ["*"] matches all languages
	LangModels   map[string]string // optional per-base-language model/voice override (e.g. "zh" -> "flux-bo-zh")
	CostPerUnit  float64           // relative cost used for cheapest-first selection
	Priority     int               // tie-breaker when cost is equal (lower wins)
}

// BaseLang extracts the lower-case BCP-47 primary subtag (e.g. "zh-CN" -> "zh").
func BaseLang(tag string) string {
	s := strings.ToLower(strings.TrimSpace(tag))
	if s == "" {
		return ""
	}
	if i := strings.IndexAny(s, "-_"); i > 0 {
		return s[:i]
	}
	return s
}

// ParseLangList splits a comma-separated language selector into unique base
// tags (e.g. "zh-CN, en-US" -> ["zh", "en"]). Empty or "multi"/"*" returns nil
// with isMulti=true for "multi"/"*".
func ParseLangList(raw string) (tags []string, isMulti bool) {
	seen := make(map[string]bool)
	for _, part := range strings.Split(raw, ",") {
		b := BaseLang(part)
		if b == "" {
			continue
		}
		if b == "multi" || b == "*" {
			isMulti = true
			continue
		}
		if !seen[b] {
			seen[b] = true
			tags = append(tags, b)
		}
	}
	return tags, isMulti
}

// SupportsLanguage reports whether cap covers every language in reqLang.
// For "multi" / "*", it requires either wildcard ["*"] or at least 2 declared
// languages. An empty reqLang matches every model.
func (c ModelCap) SupportsLanguage(reqLang string) bool {
	tags, isMulti := ParseLangList(reqLang)
	if len(tags) == 0 && !isMulti {
		return true
	}
	if len(c.Languages) == 0 {
		return false
	}
	for _, l := range c.Languages {
		if strings.TrimSpace(l) == "*" {
			return true
		}
	}
	if isMulti && len(tags) == 0 {
		return len(c.Languages) >= 2
	}
	sup := make(map[string]bool, len(c.Languages))
	for _, l := range c.Languages {
		if b := BaseLang(l); b != "" {
			sup[b] = true
		}
	}
	for _, need := range tags {
		if !sup[need] {
			return false
		}
	}
	return true
}

// ModelForLang returns the wire model/voice id for reqLang (falling back to
// c.Model if no language-specific override is declared).
func (c ModelCap) ModelForLang(reqLang string) string {
	tags, _ := ParseLangList(reqLang)
	if len(c.LangModels) > 0 {
		for _, b := range tags {
			if m := strings.TrimSpace(c.LangModels[b]); m != "" {
				return m
			}
		}
	}
	return c.Model
}

// MatchModelByName finds the declared capability entry matching modelID either
// by its default Model, Family, or any per-language LangModels value.
func MatchModelByName(models []ModelCap, modelID string) (ModelCap, bool) {
	target := strings.ToLower(strings.TrimSpace(modelID))
	if target == "" {
		return ModelCap{}, false
	}
	for _, m := range models {
		if strings.EqualFold(m.Model, target) || (m.Family != "" && strings.EqualFold(m.Family, target)) {
			return m, true
		}
		for _, lm := range m.LangModels {
			if strings.EqualFold(lm, target) {
				return m, true
			}
		}
	}
	// Prefix match for family-prefixed voice strings (e.g. "flux-hao-zh" -> "flux").
	for _, m := range models {
		if m.Family != "" && strings.HasPrefix(target, strings.ToLower(m.Family)+"-") {
			return m, true
		}
	}
	return ModelCap{}, false
}

// SelectModel picks the cheapest declared model supporting reqLang. When
// preferredModel is set and supports reqLang, it is preserved; otherwise it
// automatically selects the lowest-cost capable model (breaking ties by
// Priority, then declaration order).
func SelectModel(models []ModelCap, reqLang, preferredModel string) (ModelCap, string, bool) {
	if pref := strings.TrimSpace(preferredModel); pref != "" {
		if mc, ok := MatchModelByName(models, pref); ok && mc.SupportsLanguage(reqLang) {
			return mc, pref, true
		}
	}
	var best ModelCap
	bestCost := math.Inf(1)
	found := false
	for _, m := range models {
		if !m.SupportsLanguage(reqLang) {
			continue
		}
		cost := m.CostPerUnit
		if cost <= 0 {
			cost = math.MaxFloat64 / 2
		}
		if !found || cost < bestCost || (cost == bestCost && m.Priority < best.Priority) {
			best = m
			bestCost = cost
			found = true
		}
	}
	if !found {
		return ModelCap{}, "", false
	}
	return best, best.ModelForLang(reqLang), true
}

// ModelsSupportLanguage reports whether any model in models covers reqLang.
func ModelsSupportLanguage(models []ModelCap, reqLang string) bool {
	if len(models) == 0 {
		return true
	}
	for _, m := range models {
		if m.SupportsLanguage(reqLang) {
			return true
		}
	}
	return false
}
