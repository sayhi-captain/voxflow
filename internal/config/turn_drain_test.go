package config

import (
	"encoding/json"
	"strings"
	"testing"
)

func TestDefaultsShutdownTimeoutRaisedForDraining(t *testing.T) {
	cfg := Default()
	if cfg.Server.ShutdownTimeoutMs != 30000 {
		t.Fatalf("ShutdownTimeoutMs = %d, want 30000", cfg.Server.ShutdownTimeoutMs)
	}
}

func TestWebRTCTURNCredentialsFromEnvAndRedactedInJSON(t *testing.T) {
	env := map[string]string{
		"DEEPGRAM_API_KEY":               "dg-test",
		"OPENAI_API_KEY":                 "oa-test",
		"OPENAI_MODEL":                   "gpt-4o-mini",
		"CARTESIA_API_KEY":               "ct-test",
		"CARTESIA_VOICE_ID":              "voice-test",
		"VOXFLOW_WEBRTC_TURN_USERNAME":   "turn-user",
		"VOXFLOW_WEBRTC_TURN_CREDENTIAL": "super-secret-turn-pass",
	}
	cfg, err := Load("", func(k string) string { return env[k] })
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	if cfg.WebRTC.TURNUsername != "turn-user" {
		t.Fatalf("TURNUsername = %q, want %q", cfg.WebRTC.TURNUsername, "turn-user")
	}
	if string(cfg.WebRTC.TURNCredential) != "super-secret-turn-pass" {
		t.Fatalf("TURNCredential = %q, want secret value", string(cfg.WebRTC.TURNCredential))
	}
	raw, err := json.Marshal(cfg)
	if err != nil {
		t.Fatalf("json.Marshal: %v", err)
	}
	if strings.Contains(string(raw), "super-secret-turn-pass") {
		t.Fatalf("TURNCredential leaked into JSON: %s", string(raw))
	}
}

func TestDeepgramTTSConfigReusesDeepgramAPIKeyAndDefaultsToAura1(t *testing.T) {
	env := map[string]string{
		"DEEPGRAM_API_KEY":     "dg-shared-key",
		"OPENAI_API_KEY":       "oa-test",
		"OPENAI_MODEL":         "gpt-4o-mini",
		"VOXFLOW_TTS_PROVIDER": "deepgram",
	}
	cfg, err := Load("", func(k string) string { return env[k] })
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	if cfg.TTS.Provider != "deepgram" {
		t.Fatalf("TTS.Provider = %q, want deepgram", cfg.TTS.Provider)
	}
	if string(cfg.TTS.APIKey) != "dg-shared-key" {
		t.Fatalf("TTS.APIKey = %q, want dg-shared-key", string(cfg.TTS.APIKey))
	}
	if cfg.TTS.Model != "aura-asteria-en" {
		t.Fatalf("TTS.Model = %q, want aura-asteria-en", cfg.TTS.Model)
	}
}

func TestDrainAndPreStopDefaultsAndTURNSharedSecretRedacted(t *testing.T) {
	cfg := Default()
	if cfg.PreStopDelay() != 5*1e9 {
		t.Fatalf("PreStopDelay() = %v, want 5s", cfg.PreStopDelay())
	}
	if cfg.DrainTimeout() != 10*60*1e9 {
		t.Fatalf("DrainTimeout() = %v, want 10m (aligned with MaxCallMinutes)", cfg.DrainTimeout())
	}
	env := map[string]string{
		"DEEPGRAM_API_KEY":                  "dg-test",
		"OPENAI_API_KEY":                    "oa-test",
		"OPENAI_MODEL":                      "gpt-4o-mini",
		"CARTESIA_API_KEY":                  "ct-test",
		"CARTESIA_VOICE_ID":                 "voice-test",
		"VOXFLOW_PRESTOP_DELAY_MS":          "2500",
		"VOXFLOW_DRAIN_TIMEOUT_MS":          "120000",
		"VOXFLOW_WEBRTC_TURN_SHARED_SECRET": "coturn-hmac-secret",
		"VOXFLOW_WEBRTC_TURN_TTL_SEC":       "1800",
	}
	loaded, err := Load("", func(k string) string { return env[k] })
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	if loaded.PreStopDelay().Milliseconds() != 2500 {
		t.Fatalf("PreStopDelay = %v, want 2500ms", loaded.PreStopDelay())
	}
	if loaded.DrainTimeout().Milliseconds() != 120000 {
		t.Fatalf("DrainTimeout = %v, want 120000ms", loaded.DrainTimeout())
	}
	if loaded.WebRTC.TURNCredentialTTLSec != 1800 {
		t.Fatalf("TURNCredentialTTLSec = %d, want 1800", loaded.WebRTC.TURNCredentialTTLSec)
	}
	raw, err := json.Marshal(loaded)
	if err != nil {
		t.Fatalf("json.Marshal: %v", err)
	}
	if strings.Contains(string(raw), "coturn-hmac-secret") {
		t.Fatalf("TURNSharedSecret leaked into JSON: %s", string(raw))
	}
}
