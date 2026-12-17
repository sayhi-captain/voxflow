package config

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"log/slog"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/sayhi-captain/voxflow/internal/arbiter"
	"github.com/sayhi-captain/voxflow/internal/vad"
)

func baseEnv() map[string]string {
	return map[string]string{
		"DEEPGRAM_API_KEY":  "dg-secret",
		"OPENAI_API_KEY":    "oa-secret",
		"OPENAI_MODEL":      "gpt-4o-mini",
		"CARTESIA_API_KEY":  "ct-secret",
		"CARTESIA_VOICE_ID": "voice-123",
	}
}

func mapGetter(m map[string]string) func(string) string {
	return func(k string) string { return m[k] }
}

func TestLoadLayeredPrecedenceFileThenEnv(t *testing.T) {
	dir := t.TempDir()
	cfgPath := filepath.Join(dir, "config.json")
	raw := `{
		"server": {"addr": "0.0.0.0:9090", "max_calls": 4},
		"vad": {"strategy": "energy", "min_speech_ms": 160},
		"endpoint": {
			"strategy": "dynamic_lexical",
			"fixed_silence_ms": 800,
			"hesitation_words": ["erm", "wait"],
			"terminal_phrases": ["later"]
		},
		"tts": {"model": "sonic-3"}
	}`
	if err := os.WriteFile(cfgPath, []byte(raw), 0o600); err != nil {
		t.Fatal(err)
	}

	env := baseEnv()
	env["VOXFLOW_FIXED_SILENCE_MS"] = "650" // env must override JSON file
	env["OPENAI_PROVIDER"] = "deepseek"

	cfg, err := Load(cfgPath, mapGetter(env))
	if err != nil {
		t.Fatalf("Load failed: %v", err)
	}
	if cfg.Server.Addr != "0.0.0.0:9090" || cfg.Server.MaxCalls != 4 {
		t.Fatalf("server = %+v", cfg.Server)
	}
	if cfg.VAD.MinSpeechMs != 160 {
		t.Fatalf("vad.min_speech_ms = %d, want 160", cfg.VAD.MinSpeechMs)
	}
	if cfg.Endpoint.FixedSilenceMs != 650 {
		t.Fatalf("endpoint.fixed_silence_ms = %d, want 650 (env override)", cfg.Endpoint.FixedSilenceMs)
	}
	if cfg.LLM.Provider != "deepseek" {
		t.Fatalf("llm.provider = %q, want deepseek", cfg.LLM.Provider)
	}
	if len(cfg.Endpoint.HesitationWords) != 2 || cfg.Endpoint.HesitationWords[0] != "erm" {
		t.Fatalf("hesitation_words = %v", cfg.Endpoint.HesitationWords)
	}
}

func TestLoadRejectsUnknownFieldsAndMissingSecrets(t *testing.T) {
	dir := t.TempDir()
	badPath := filepath.Join(dir, "bad.json")
	if err := os.WriteFile(badPath, []byte(`{"unknown_key": 1}`), 0o600); err != nil {
		t.Fatal(err)
	}
	if _, err := Load(badPath, mapGetter(baseEnv())); err == nil || !strings.Contains(err.Error(), "unknown_key") {
		t.Fatalf("expected unknown field error, got %v", err)
	}
	if _, err := Load("", mapGetter(map[string]string{})); err == nil || !strings.Contains(err.Error(), "DEEPGRAM_API_KEY") {
		t.Fatalf("expected missing credentials error, got %v", err)
	}
}

func TestLoadRejectsUnimplementedModelStrategies(t *testing.T) {
	env := baseEnv()
	env["VOXFLOW_VAD_STRATEGY"] = vad.StrategySilero
	_, err := Load("", mapGetter(env))
	if !errors.Is(err, vad.ErrModelNotImplemented) {
		t.Fatalf("expected vad.ErrModelNotImplemented, got %v", err)
	}

	env = baseEnv()
	env["VOXFLOW_ENDPOINT_STRATEGY"] = arbiter.StrategySmartTurn
	_, err = Load("", mapGetter(env))
	if !errors.Is(err, arbiter.ErrModelNotImplemented) {
		t.Fatalf("expected arbiter.ErrModelNotImplemented, got %v", err)
	}
}

func TestSecretNeverSerializesOrLogs(t *testing.T) {
	cfg, err := Load("", mapGetter(baseEnv()))
	if err != nil {
		t.Fatal(err)
	}
	b, err := json.Marshal(cfg)
	if err != nil {
		t.Fatal(err)
	}
	for _, secret := range []string{"dg-secret", "oa-secret", "ct-secret"} {
		if strings.Contains(string(b), secret) {
			t.Fatalf("secret %q leaked into JSON: %s", secret, string(b))
		}
	}
	var buf bytes.Buffer
	log := slog.New(slog.NewTextHandler(&buf, nil))
	log.LogAttrs(context.Background(), slog.LevelInfo, "check", slog.Any("key", cfg.LLM.APIKey))
	if strings.Contains(buf.String(), "oa-secret") || !strings.Contains(buf.String(), "[redacted]") {
		t.Fatalf("secret log output = %s", buf.String())
	}
}
