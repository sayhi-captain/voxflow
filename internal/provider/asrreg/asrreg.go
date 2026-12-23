// Package asrreg is the registry of streaming-ASR vendors. Adding a vendor is
// one Register call: config discovery (API key / model / URL env vars named
// <NAME>_API_KEY, <NAME>_MODEL, <NAME>_URL, <NAME>_LANGUAGE), model
// capabilities, auto-selection and dialing all derive from the Spec.
package asrreg

import (
	"context"
	"strings"

	"github.com/sayhi-captain/voxflow/internal/provider"
	"github.com/sayhi-captain/voxflow/internal/provider/deepgram"
	"github.com/sayhi-captain/voxflow/internal/provider/gladia"
)

// Stream is one live recognition session (structurally identical to live.ASR).
type Stream interface {
	provider.StreamingASR
	Close() error
}

// Params are the resolved per-call dial parameters.
type Params struct {
	APIKey, Model, Language, URL string
}

// Spec describes one ASR vendor and its declared model capabilities.
type Spec struct {
	Name         string // lower-case id, also the env var prefix when upper-cased
	DefaultModel string
	DefaultURL   string
	// DefaultLanguage applies when the user configured none ("" = keep global default).
	DefaultLanguage string
	Models          []provider.ModelCap
	Dial            func(ctx context.Context, p Params) (Stream, error)
}

// EnvPrefix returns the env var prefix, e.g. "GLADIA".
func (s Spec) EnvPrefix() string { return strings.ToUpper(s.Name) }

// SupportsLanguage reports whether any declared model for this vendor covers lang.
func (s Spec) SupportsLanguage(lang string) bool {
	return provider.ModelsSupportLanguage(s.Models, lang)
}

// SelectModel picks the cheapest declared model supporting lang, honoring
// preferred when it already supports lang.
func (s Spec) SelectModel(lang, preferred string) (provider.ModelCap, string, bool) {
	if len(s.Models) == 0 {
		m := preferred
		if m == "" {
			m = s.DefaultModel
		}
		return provider.ModelCap{Model: m, Endpoint: s.DefaultURL}, m, m != ""
	}
	return provider.SelectModel(s.Models, lang, preferred)
}

// specs is ordered by auto-selection priority: multilingual-first.
var specs = []Spec{
	{
		Name: "gladia", DefaultModel: gladia.DefaultModel, DefaultURL: gladia.DefaultURL,
		DefaultLanguage: "multi",
		Models:          gladia.ASRModels,
		Dial: func(ctx context.Context, p Params) (Stream, error) {
			return gladia.Dial(ctx, gladia.Config{APIKey: p.APIKey, Model: p.Model, Language: p.Language, URL: p.URL})
		},
	},
	{
		Name: "deepgram", DefaultModel: deepgram.DefaultASRModel, DefaultURL: deepgram.DefaultURL,
		Models: deepgram.ASRModels,
		Dial: func(ctx context.Context, p Params) (Stream, error) {
			return deepgram.Dial(ctx, deepgram.Config{APIKey: p.APIKey, Model: p.Model, Language: p.Language, URL: p.URL})
		},
	},
}

// Register adds (or replaces) a vendor; earlier registrations win auto-selection.
func Register(s Spec) {
	for i := range specs {
		if specs[i].Name == s.Name {
			specs[i] = s
			return
		}
	}
	specs = append(specs, s)
}

// Lookup finds a vendor by case-insensitive name.
func Lookup(name string) (Spec, bool) {
	name = strings.ToLower(strings.TrimSpace(name))
	for _, s := range specs {
		if s.Name == name {
			return s, true
		}
	}
	return Spec{}, false
}

// Names lists registered vendors in priority order.
func Names() []string {
	out := make([]string, len(specs))
	for i, s := range specs {
		out[i] = s.Name
	}
	return out
}

// Detect returns the first vendor whose <NAME>_API_KEY is set.
func Detect(getenv func(string) string) (Spec, bool) {
	for _, s := range specs {
		if strings.TrimSpace(getenv(s.EnvPrefix()+"_API_KEY")) != "" {
			return s, true
		}
	}
	return Spec{}, false
}
