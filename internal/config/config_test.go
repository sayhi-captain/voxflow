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

func TestLoadModelStrategies(t *testing.T) {
	env := baseEnv()
	env["VOXFLOW_VAD_STRATEGY"] = vad.StrategySilero
	_, err := Load("", mapGetter(env))
	if !errors.Is(err, vad.ErrModelNotImplemented) {
		t.Fatalf("expected vad.ErrModelNotImplemented, got %v", err)
	}

	env = baseEnv()
	env["VOXFLOW_ENDPOINT_STRATEGY"] = arbiter.StrategyDynamicProb
	cfg, err := Load("", mapGetter(env))
	if err != nil {
		t.Fatalf("expected dynamic_prob strategy to load, got %v", err)
	}
	ep, err := cfg.NewEndpoint()
	if err != nil {
		t.Fatalf("NewEndpoint failed: %v", err)
	}
	if _, ok := ep.(arbiter.ProbAware); !ok {
		t.Fatal("dynamic_prob endpoint should implement arbiter.ProbAware")
	}

	env = baseEnv()
	env["VOXFLOW_ENDPOINT_STRATEGY"] = "smart_turn"
	if _, err := Load("", mapGetter(env)); err == nil {
		t.Fatal("deprecated smart_turn strategy should be rejected")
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

func TestInferenceConfigAndPredictor(t *testing.T) {
	env := baseEnv()
	cfg, err := Load("", mapGetter(env))
	if err != nil {
		t.Fatal(err)
	}
	pred, err := cfg.NewTurnPredictor()
	if err != nil || pred != nil {
		t.Fatalf("empty socket should return (nil, nil), got (%v, %v)", pred, err)
	}

	env["VOXFLOW_INFER_SOCKET"] = "/run/voice/infer.sock"
	env["VOXFLOW_INFER_TIMEOUT_MS"] = "120"
	env["VOXFLOW_W_MIN_MS"] = "300"
	env["VOXFLOW_W_MAX_MS"] = "1600"
	env["VOXFLOW_W_MAX_DIGIT_MS"] = "2600"
	env["VOXFLOW_P_HI"] = "0.92"
	env["VOXFLOW_P_LO"] = "0.60"
	cfg, err = Load("", mapGetter(env))
	if err != nil {
		t.Fatal(err)
	}
	if cfg.Inference.TimeoutMs != 120 ||
		cfg.Endpoint.WMinMs != 300 ||
		cfg.Endpoint.WMaxMs != 1600 ||
		cfg.Endpoint.WMaxDigitMs != 2600 ||
		cfg.Endpoint.PHi != 0.92 ||
		cfg.Endpoint.PLo != 0.60 {
		t.Fatalf("unexpected overrides: infer=%+v endpoint=%+v", cfg.Inference, cfg.Endpoint)
	}
	expCfg := cfg.ExperimentConfig()
	if expCfg.Endpoint.WMinMs != 300 || expCfg.Endpoint.WMaxMs != 1600 || expCfg.Endpoint.WMaxDigitMs != 2600 ||
		expCfg.Endpoint.PHi != 0.92 || expCfg.Endpoint.PLo != 0.60 {
		t.Fatalf("ExperimentConfig().Endpoint = %+v", expCfg.Endpoint)
	}
	h1 := expCfg.Hash()
	env["VOXFLOW_W_MAX_DIGIT_MS"] = "3000"
	cfg2, err := Load("", mapGetter(env))
	if err != nil {
		t.Fatal(err)
	}
	if cfg2.ExperimentConfig().Hash() == h1 {
		t.Fatal("changing VOXFLOW_W_MAX_DIGIT_MS must change ExperimentConfig().Hash()")
	}
	pred, err = cfg.NewTurnPredictor()
	if err != nil || pred == nil {
		t.Fatalf("configured socket should construct predictor, got (%v, %v)", pred, err)
	}
}

func TestProfilePresetsAndExplicitOverride(t *testing.T) {
	env := baseEnv()
	env["VOXFLOW_PROFILE"] = "patient"
	cfg, err := Load("", mapGetter(env))
	if err != nil {
		t.Fatalf("Load patient profile failed: %v", err)
	}
	if cfg.Endpoint.WMaxMs != 1600 || cfg.BargeIn.DLongMs != 750 {
		t.Fatalf("patient profile mismatch: endpoint=%+v barge=%+v", cfg.Endpoint, cfg.BargeIn)
	}

	// Explicit env override still takes precedence over profile.
	env["VOXFLOW_W_MAX_MS"] = "1400"
	cfg, err = Load("", mapGetter(env))
	if err != nil {
		t.Fatalf("Load patient + override failed: %v", err)
	}
	if cfg.Endpoint.WMaxMs != 1400 {
		t.Fatalf("explicit override lost: WMaxMs=%d, want 1400", cfg.Endpoint.WMaxMs)
	}

	// Unknown profile must fail fast.
	env["VOXFLOW_PROFILE"] = "turbo_unknown"
	if _, err := Load("", mapGetter(env)); err == nil {
		t.Fatal("expected error for unknown VOXFLOW_PROFILE")
	}
}

func TestPhase3LowLatencyEnvOverridesAndValidation(t *testing.T) {
	// Defaults remain backwards-compatible.
	cfg, err := Load("", mapGetter(baseEnv()))
	if err != nil {
		t.Fatalf("default Load failed: %v", err)
	}
	if cfg.Endpoint.EnablePrefetch {
		t.Fatal("EnablePrefetch should default to false")
	}
	if cfg.Endpoint.PPrefetch != 0.6 {
		t.Fatalf("PPrefetch = %v, want 0.6", cfg.Endpoint.PPrefetch)
	}
	if cfg.Session.FillerDelayMs != 0 {
		t.Fatalf("FillerDelayMs = %d, want 0", cfg.Session.FillerDelayMs)
	}
	if cfg.TTS.MaxBufferDelayMs != 0 {
		t.Fatalf("MaxBufferDelayMs = %d, want 0", cfg.TTS.MaxBufferDelayMs)
	}

	// Env overrides apply cleanly and propagate PPrefetch to ExperimentConfig.
	env := baseEnv()
	env["VOXFLOW_ENABLE_PREFETCH"] = "true"
	env["VOXFLOW_P_PREFETCH"] = "0.65"
	env["VOXFLOW_FILLER_DELAY_MS"] = "800"
	env["CARTESIA_MAX_BUFFER_DELAY_MS"] = "150"
	cfg, err = Load("", mapGetter(env))
	if err != nil {
		t.Fatalf("Load with Phase 3 overrides failed: %v", err)
	}
	if !cfg.Endpoint.EnablePrefetch || cfg.Endpoint.PPrefetch != 0.65 ||
		cfg.Session.FillerDelayMs != 800 || cfg.TTS.MaxBufferDelayMs != 150 {
		t.Fatalf("unexpected overrides: endpoint=%+v session=%+v tts=%+v", cfg.Endpoint, cfg.Session, cfg.TTS)
	}
	if got := cfg.ExperimentConfig().Endpoint.PPrefetch; got != 0.65 {
		t.Fatalf("ExperimentConfig().Endpoint.PPrefetch = %v, want 0.65", got)
	}

	// Invalid bounds must fail fast.
	bad := baseEnv()
	bad["VOXFLOW_P_PREFETCH"] = "1.5"
	if _, err := Load("", mapGetter(bad)); err == nil {
		t.Fatal("expected error for VOXFLOW_P_PREFETCH > 1")
	}
	bad = baseEnv()
	bad["VOXFLOW_FILLER_DELAY_MS"] = "-10"
	if _, err := Load("", mapGetter(bad)); err == nil {
		t.Fatal("expected error for negative VOXFLOW_FILLER_DELAY_MS")
	}
	bad = baseEnv()
	bad["CARTESIA_MAX_BUFFER_DELAY_MS"] = "-1"
	if _, err := Load("", mapGetter(bad)); err == nil {
		t.Fatal("expected error for negative CARTESIA_MAX_BUFFER_DELAY_MS")
	}
}
