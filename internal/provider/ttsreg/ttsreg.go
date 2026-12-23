// Package ttsreg is the registry of TTS vendors. Adding a vendor is one
// Register call: its env vars (<PREFIX>_API_KEY / _VOICE_ID / _MODEL / _URL),
// defaults, model capabilities, auto-selection and construction all derive
// from the Spec.
package ttsreg

import (
	"log/slog"
	"strings"

	"github.com/sayhi-captain/voxflow/internal/provider"
	"github.com/sayhi-captain/voxflow/internal/provider/cartesia"
	"github.com/sayhi-captain/voxflow/internal/provider/deepgram"
)

// Params are the resolved vendor-agnostic settings. Vendors ignore fields they
// have no use for (Version / MaxBufferDelayMs are Cartesia tuning).
type Params struct {
	APIKey, VoiceID, Model, URL, Version string
	MaxBufferDelayMs                     *int
	Log                                  *slog.Logger
}

// Synth is a constructed synthesizer; Warm/Close are optional extras.
type Synth interface {
	provider.StreamingTTS
	Close() error
}

// Spec describes one TTS vendor and its declared model capabilities.
type Spec struct {
	Name string // lower-case id
	// Prefix of vendor env vars, e.g. "CARTESIA" -> CARTESIA_API_KEY.
	Prefix string
	// KeyEnvs are the env vars checked for the API key, in order.
	KeyEnvs []string
	// AutoDetect marks vendors selected automatically when their key is present
	// (vendors sharing a key with another component must be chosen explicitly).
	AutoDetect                             bool
	DefaultModel, DefaultURL, DefaultVoice string
	Models                                 []provider.ModelCap
	New                                    func(Params) (Synth, error)
}

// RequiresVoice reports whether the user must supply a voice id.
func (s Spec) RequiresVoice() bool { return s.DefaultVoice == "" }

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
		return provider.ModelCap{Model: m, Endpoint: s.DefaultURL, DefaultVoice: s.DefaultVoice}, m, m != ""
	}
	return provider.SelectModel(s.Models, lang, preferred)
}

var specs = []Spec{
	{
		Name: "cartesia", Prefix: "CARTESIA", KeyEnvs: []string{"CARTESIA_API_KEY"}, AutoDetect: true,
		DefaultModel: cartesia.DefaultModel, DefaultURL: cartesia.DefaultURL,
		Models: cartesia.TTSModels,
		New: func(p Params) (Synth, error) {
			return cartesia.New(cartesia.Config{APIKey: p.APIKey, VoiceID: p.VoiceID, Model: p.Model,
				Version: p.Version, URL: p.URL, MaxBufferDelayMs: p.MaxBufferDelayMs})
		},
	},
	{
		Name: "deepgram", Prefix: "DEEPGRAM_TTS", KeyEnvs: []string{"DEEPGRAM_TTS_API_KEY", "DEEPGRAM_API_KEY"},
		DefaultModel: deepgram.DefaultTTSModel, DefaultURL: deepgram.DefaultTTSURL, DefaultVoice: deepgram.DefaultTTSModel,
		Models: deepgram.TTSModels,
		New: func(p Params) (Synth, error) {
			return deepgram.NewTTS(deepgram.TTSConfig{APIKey: p.APIKey, Model: p.Model, Voice: p.VoiceID, URL: p.URL, Log: p.Log})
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

// Detect returns the first auto-detectable vendor whose API key env var is set.
func Detect(getenv func(string) string) (Spec, bool) {
	for _, s := range specs {
		if !s.AutoDetect {
			continue
		}
		for _, k := range s.KeyEnvs {
			if strings.TrimSpace(getenv(k)) != "" {
				return s, true
			}
		}
	}
	return Spec{}, false
}
