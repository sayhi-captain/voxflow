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
	if err := num(pre+"_MAX_BUFFER_DELAY_MS", &cfg.TTS.MaxBufferDelayMs); err != nil {
		return err
	}
	return applyTTSFallbackEnv(cfg, getenv, str)
}

func applyTTSFallbackEnv(cfg *Config, getenv func(string) string, str func(string, *string)) error {
	get := func(k string) string { return strings.TrimSpace(getenv(k)) }
	fbName := strings.ToLower(get("VOXFLOW_TTS_FALLBACK_PROVIDER"))
	if fbName == "none" || fbName == "off" {
		cfg.TTS.FallbackProvider = ""
		cfg.TTS.FallbackAPIKey = ""
		return nil
	}
	if fbName == "" {
		fbName = strings.ToLower(strings.TrimSpace(cfg.TTS.FallbackProvider))
	}

	var spec ttsreg.Spec
	var ok bool
	if fbName == "" || fbName == strategyAuto {
		spec, ok = detectFallbackTTS(cfg, get)
		if !ok {
			return nil
		}
		fbName = spec.Name
	} else {
		spec, ok = ttsreg.Lookup(fbName)
		if !ok {
			return fmt.Errorf("tts.fallback_provider: unknown provider %q (want %s)", fbName, strings.Join(ttsreg.Names(), "|"))
		}
	}
	if strings.EqualFold(spec.Name, cfg.TTS.Provider) {
		return nil
	}

	cfg.TTS.FallbackProvider = spec.Name
	if cfg.TTS.FallbackModel == "" {
		cfg.TTS.FallbackModel = spec.DefaultModel
	}
	if cfg.TTS.FallbackURL == "" {
		cfg.TTS.FallbackURL = spec.DefaultURL
	}
	if cfg.TTS.FallbackVoiceID == "" && spec.DefaultVoice != "" {
		cfg.TTS.FallbackVoiceID = spec.DefaultVoice
	}
	if k := get("VOXFLOW_TTS_FALLBACK_API_KEY"); k != "" {
		cfg.TTS.FallbackAPIKey = Secret(k)
	} else if cfg.TTS.FallbackAPIKey == "" {
		for _, k := range spec.KeyEnvs {
			if v := get(k); v != "" {
				cfg.TTS.FallbackAPIKey = Secret(v)
				break
			}
		}
	}
	pre := spec.Prefix
	str(pre+"_VOICE_ID", &cfg.TTS.FallbackVoiceID)
	str(pre+"_VOICE", &cfg.TTS.FallbackVoiceID)
	str(pre+"_MODEL", &cfg.TTS.FallbackModel)
	str(pre+"_URL", &cfg.TTS.FallbackURL)
	str("VOXFLOW_TTS_FALLBACK_VOICE_ID", &cfg.TTS.FallbackVoiceID)
	str("VOXFLOW_TTS_FALLBACK_VOICE", &cfg.TTS.FallbackVoiceID)
	str("VOXFLOW_TTS_FALLBACK_MODEL", &cfg.TTS.FallbackModel)
	str("VOXFLOW_TTS_FALLBACK_URL", &cfg.TTS.FallbackURL)
	return nil
}

func detectFallbackTTS(cfg *Config, get func(string) string) (ttsreg.Spec, bool) {
	for _, name := range ttsreg.Names() {
		if strings.EqualFold(name, cfg.TTS.Provider) {
			continue
		}
		spec, ok := ttsreg.Lookup(name)
		if !ok {
			continue
		}
		switch spec.Name {
		case "cartesia":
			if get("CARTESIA_API_KEY") != "" && (get("CARTESIA_VOICE_ID") != "" || get("CARTESIA_VOICE") != "") {
				return spec, true
			}
		case "deepgram":
			if get("DEEPGRAM_TTS_API_KEY") != "" || get("DEEPGRAM_API_KEY") != "" {
				return spec, true
			}
		case "openai":
			// Only auto-fallback to OpenAI TTS when a dedicated OPENAI_TTS_API_KEY
			// is set, or when OPENAI_API_KEY is pointing to official OpenAI (not a
			// third-party LLM gateway like DeepSeek/OpenRouter).
			if get("OPENAI_TTS_API_KEY") != "" {
				return spec, true
			}
			base := strings.ToLower(strings.TrimSpace(cfg.LLM.BaseURL))
			if get("OPENAI_API_KEY") != "" && (base == "" || strings.Contains(base, "api.openai.com")) {
				return spec, true
			}
		default:
			for _, k := range spec.KeyEnvs {
				if get(k) != "" {
					return spec, true
				}
			}
		}
	}
	return ttsreg.Spec{}, false
}
