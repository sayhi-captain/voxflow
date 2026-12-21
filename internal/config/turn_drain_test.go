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
