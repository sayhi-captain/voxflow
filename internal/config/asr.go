package config

import (
	"fmt"
	"strings"

	"github.com/sayhi-captain/voxflow/internal/provider/asrreg"
)

// applyASREnv selects the ASR vendor (explicit VOXFLOW_ASR_PROVIDER, else the
// first registered vendor with an API key present, else the configured default)
// and reads that vendor's <NAME>_{API_KEY,MODEL,URL,LANGUAGE} variables.
func applyASREnv(cfg *Config, getenv func(string) string, str func(string, *string)) error {
	get := func(k string) string { return strings.TrimSpace(getenv(k)) }
	name := strings.ToLower(get("VOXFLOW_ASR_PROVIDER"))
	if name == "" || name == strategyAuto {
		name = ""
		if spec, ok := asrreg.Detect(getenv); ok {
			name = spec.Name
		}
	}
	if name == "" {
		name = strings.ToLower(strings.TrimSpace(cfg.ASR.Provider))
	}
	if name == "" {
		names := asrreg.Names()
		name = names[len(names)-1]
	}
	spec, ok := asrreg.Lookup(name)
	if !ok {
		return fmt.Errorf("asr.provider: unknown provider %q (want %s)", name, strings.Join(asrreg.Names(), "|"))
	}
	switchedVendor := !strings.EqualFold(cfg.ASR.Provider, spec.Name)
	cfg.ASR.Provider = spec.Name
	if switchedVendor {
		cfg.ASR.Model, cfg.ASR.URL = spec.DefaultModel, spec.DefaultURL
	}
	pre := spec.EnvPrefix()
	if k := get(pre + "_API_KEY"); k != "" {
		cfg.ASR.APIKey = Secret(k)
	}
	str(pre+"_MODEL", &cfg.ASR.Model)
	str(pre+"_URL", &cfg.ASR.URL)
	// A vendor-level default language (e.g. multilingual code-switching) applies
	// unless the user chose one explicitly.
	if spec.DefaultLanguage != "" && get("VOXFLOW_LANGUAGE") == "" && get(pre+"_LANGUAGE") == "" {
		cfg.ASR.Language, cfg.Session.DefaultLanguage = spec.DefaultLanguage, spec.DefaultLanguage
	}
	str(pre+"_LANGUAGE", &cfg.ASR.Language)
	str(pre+"_LANGUAGE", &cfg.Session.DefaultLanguage)
	return applyASRFallbackEnv(cfg, getenv, str)
}

// applyASRFallbackEnv resolves an optional secondary ASR vendor for automatic
// circuit-breaker failover. Mirrors applyTTSFallbackEnv:
//   - VOXFLOW_ASR_FALLBACK_PROVIDER=none disables fallback explicitly.
//   - An explicit provider name uses its <NAME>_API_KEY (or VOXFLOW_ASR_FALLBACK_API_KEY).
//   - When unset, auto-detects another registered ASR vendor whose API key is set.
func applyASRFallbackEnv(cfg *Config, getenv func(string) string, str func(string, *string)) error {
	get := func(k string) string { return strings.TrimSpace(getenv(k)) }
	fbName := strings.ToLower(get("VOXFLOW_ASR_FALLBACK_PROVIDER"))
	if fbName == "none" || fbName == "off" || fbName == "false" {
		cfg.ASR.FallbackProvider = ""
		cfg.ASR.FallbackAPIKey = ""
		cfg.ASR.FallbackModel = ""
		cfg.ASR.FallbackURL = ""
		return nil
	}
	if fbName == "" {
		fbName = strings.ToLower(strings.TrimSpace(cfg.ASR.FallbackProvider))
	}
	if fbName == "" {
		for _, candidate := range asrreg.Names() {
			if strings.EqualFold(candidate, cfg.ASR.Provider) {
				continue
			}
			spec, ok := asrreg.Lookup(candidate)
			if !ok {
				continue
			}
			if get(spec.EnvPrefix()+"_API_KEY") != "" {
				fbName = spec.Name
				break
			}
		}
	}
	if fbName == "" || strings.EqualFold(fbName, cfg.ASR.Provider) {
		return nil
	}
	spec, ok := asrreg.Lookup(fbName)
	if !ok {
		return fmt.Errorf("asr.fallback_provider: unknown provider %q (want %s)", fbName, strings.Join(asrreg.Names(), "|"))
	}
	cfg.ASR.FallbackProvider = spec.Name
	if cfg.ASR.FallbackModel == "" {
		cfg.ASR.FallbackModel = spec.DefaultModel
	}
	if cfg.ASR.FallbackURL == "" {
		cfg.ASR.FallbackURL = spec.DefaultURL
	}
	pre := spec.EnvPrefix()
	if k := get("VOXFLOW_ASR_FALLBACK_API_KEY"); k != "" {
		cfg.ASR.FallbackAPIKey = Secret(k)
	} else if k := get(pre + "_API_KEY"); k != "" {
		cfg.ASR.FallbackAPIKey = Secret(k)
	}
	str(pre+"_MODEL", &cfg.ASR.FallbackModel)
	str("VOXFLOW_ASR_FALLBACK_MODEL", &cfg.ASR.FallbackModel)
	str(pre+"_URL", &cfg.ASR.FallbackURL)
	str("VOXFLOW_ASR_FALLBACK_URL", &cfg.ASR.FallbackURL)
	return nil
}
