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
	return nil
}
