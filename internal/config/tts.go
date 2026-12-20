package config

import (
	"fmt"
	"strings"

	"github.com/sayhi-captain/voxflow/internal/provider/ttsreg"
)

// applyTTSEnv selects the TTS vendor (explicit VOXFLOW_TTS_PROVIDER, else the
// first auto-detectable registered vendor with a key present, else the
// configured default) and reads its <PREFIX>_* environment variables.
func applyTTSEnv(cfg *Config, getenv func(string) string, str func(string, *string), num func(string, *int) error) error {
	get := func(k string) string { return strings.TrimSpace(getenv(k)) }
	name := strings.ToLower(get("VOXFLOW_TTS_PROVIDER"))
	if name == "" || name == strategyAuto {
		name = ""
		if spec, ok := ttsreg.Detect(getenv); ok {
			name = spec.Name
		}
	}
	if name == "" {
		name = strings.ToLower(strings.TrimSpace(cfg.TTS.Provider))
	}
	if name == "" {
		names := ttsreg.Names()
		name = names[0]
	}
	spec, ok := ttsreg.Lookup(name)
	if !ok {
		return fmt.Errorf("tts.provider: unknown provider %q (want %s)", name, strings.Join(ttsreg.Names(), "|"))
	}
	switchedVendor := !strings.EqualFold(cfg.TTS.Provider, spec.Name)
	cfg.TTS.Provider = spec.Name
	if switchedVendor {
		cfg.TTS.Model, cfg.TTS.URL, cfg.TTS.VoiceID = spec.DefaultModel, spec.DefaultURL, spec.DefaultVoice
	}
	if cfg.TTS.Model == "" {
		cfg.TTS.Model = spec.DefaultModel
	}
	if cfg.TTS.URL == "" {
		cfg.TTS.URL = spec.DefaultURL
	}
	if cfg.TTS.VoiceID == "" && spec.DefaultVoice != "" {
		cfg.TTS.VoiceID = spec.DefaultVoice
	}
	for _, k := range spec.KeyEnvs {
		if v := get(k); v != "" {
			cfg.TTS.APIKey = Secret(v)
			break
		}
	}
	pre := spec.Prefix
	str(pre+"_VOICE_ID", &cfg.TTS.VoiceID)
	str(pre+"_VOICE", &cfg.TTS.VoiceID)
	str(pre+"_MODEL", &cfg.TTS.Model)
	str(pre+"_URL", &cfg.TTS.URL)
	str(pre+"_VERSION", &cfg.TTS.Version)
	return num(pre+"_MAX_BUFFER_DELAY_MS", &cfg.TTS.MaxBufferDelayMs)
}
