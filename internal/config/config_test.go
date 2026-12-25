package config

import (
	"bytes"
	"context"
	"encoding/json"
	"log/slog"
	"net"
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
		"vad": {"min_speech_ms": 160},
		"endpoint": {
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

func TestLoadRejectsUnknownFieldsRemovedEnumsAndMissingSecrets(t *testing.T) {
	dir := t.TempDir()
	for _, raw := range []string{
		`{"unknown_key": 1}`,
		`{"vad": {"strategy": "silero"}}`,
		`{"endpoint": {"strategy": "fixed"}}`,
		`{"barge_in": {"strategy": "disabled"}}`,
		`{"session": {"profile": "snappy"}}`,
		`{"inference": {"model": "x"}}`,
	} {
		badPath := filepath.Join(dir, "bad.json")
		if err := os.WriteFile(badPath, []byte(raw), 0o600); err != nil {
			t.Fatal(err)
		}
		if _, err := Load(badPath, mapGetter(baseEnv())); err == nil {
			t.Fatalf("expected strict unknown-field error for %s", raw)
		}
	}
	if _, err := Load("", mapGetter(map[string]string{})); err == nil || !strings.Contains(err.Error(), "DEEPGRAM_API_KEY") {
		t.Fatalf("expected missing credentials error, got %v", err)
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
	if cfg.EndpointStrategy() != arbiter.StrategyDynamicProb {
		t.Fatalf("EndpointStrategy = %q, want dynamic_prob", cfg.EndpointStrategy())
	}
	ep, err := cfg.NewEndpoint()
	if err != nil {
		t.Fatalf("NewEndpoint failed: %v", err)
	}
	if _, ok := ep.(arbiter.ProbAware); !ok {
		t.Fatal("dynamic_prob endpoint should implement arbiter.ProbAware")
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
	if expCfg.Barge.Strategy != arbiter.BargeTwoStage {
		t.Fatalf("Barge.Strategy = %q, want two_stage", expCfg.Barge.Strategy)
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

func TestContinuousResponsivenessAndExplicitOverride(t *testing.T) {
	loadWith := func(r string) Config {
		t.Helper()
		env := baseEnv()
		env["VOXFLOW_RESPONSIVENESS"] = r
		cfg, err := Load("", mapGetter(env))
		if err != nil {
			t.Fatalf("Load(responsiveness=%s) failed: %v", r, err)
		}
		return cfg
	}
	cfgPat := loadWith("0.15")
	cfgBal := loadWith("0.5")
	cfgSnap := loadWith("0.85")
	if cfgPat.Endpoint.WMaxMs <= cfgBal.Endpoint.WMaxMs || cfgBal.Endpoint.WMaxMs <= cfgSnap.Endpoint.WMaxMs {
		t.Fatalf("expected patient > balanced > snappy WMaxMs, got %d / %d / %d",
			cfgPat.Endpoint.WMaxMs, cfgBal.Endpoint.WMaxMs, cfgSnap.Endpoint.WMaxMs)
	}
	if cfgPat.BargeIn.DLongMs <= cfgBal.BargeIn.DLongMs || cfgBal.BargeIn.DLongMs <= cfgSnap.BargeIn.DLongMs {
		t.Fatalf("expected patient > balanced > snappy DLongMs, got %d / %d / %d",
			cfgPat.BargeIn.DLongMs, cfgBal.BargeIn.DLongMs, cfgSnap.BargeIn.DLongMs)
	}

	cfgMax := loadWith("1.0")
	if cfgMax.Endpoint.WMinMs != 150 || cfgMax.Endpoint.WMaxMs != 900 || cfgMax.BargeIn.DLongMs != 360 {
		t.Fatalf("responsiveness=1.0 mismatch: endpoint=%+v barge=%+v", cfgMax.Endpoint, cfgMax.BargeIn)
	}

	// Explicit env override takes precedence over responsiveness curve.
	env := baseEnv()
	env["VOXFLOW_RESPONSIVENESS"] = "0.15"
	env["VOXFLOW_W_MAX_MS"] = "1400"
	cfg, err := Load("", mapGetter(env))
	if err != nil {
		t.Fatalf("Load responsiveness + override failed: %v", err)
	}
	if cfg.Endpoint.WMaxMs != 1400 {
		t.Fatalf("explicit override lost: WMaxMs=%d, want 1400", cfg.Endpoint.WMaxMs)
	}

	// Default EffectiveResponsiveness is balanced (0.5) and matches the
	// G1-calibrated Phase 6 v4 endpoint preset (eval/configs/dynamic_prob_unified_v4.json).
	defCfg, err := Load("", mapGetter(baseEnv()))
	if err != nil {
		t.Fatal(err)
	}
	if defCfg.EffectiveResponsiveness() != 0.5 {
		t.Fatalf("EffectiveResponsiveness = %v, want 0.5", defCfg.EffectiveResponsiveness())
	}
	if defCfg.Endpoint.WMinMs != 300 || defCfg.Endpoint.WMaxMs != 1350 ||
		defCfg.Endpoint.PHi != 0.86 || defCfg.Endpoint.PLo != 0.55 {
		t.Fatalf("default Endpoint = %+v, want calibrated 300/1350/0.86/0.55", defCfg.Endpoint)
	}
	if cfgBal.Endpoint.WMinMs != 300 || cfgBal.Endpoint.WMaxMs != 1350 ||
		cfgBal.Endpoint.PHi != 0.86 || cfgBal.Endpoint.PLo != 0.55 {
		t.Fatalf("responsiveness=0.5 Endpoint = %+v, want calibrated 300/1350/0.86/0.55", cfgBal.Endpoint)
	}

	// Shipped defaults include EN+ZH bare short commands out of the box.
	defMatcher := defCfg.BargeConfig().EscapeMatcher
	if defMatcher == nil || !defMatcher("stop.") || !defMatcher("Wait") || !defMatcher("hold on") ||
		!defMatcher("不对") || !defMatcher("停下") || !defMatcher("等等") || !defMatcher("换一个") ||
		defMatcher("no problem") || defMatcher("I know") {
		t.Fatalf("unexpected default EscapeMatcher behavior for phrases=%v", defCfg.BargeIn.EscapePhrases)
	}

	// Escape phrases wire directly from env into BargeConfig().EscapeMatcher.
	escEnv := baseEnv()
	escEnv["INFER_ESCAPE_PHRASES"] = "stop, wait, hold on"
	escCfg, err := Load("", mapGetter(escEnv))
	if err != nil {
		t.Fatalf("Load(INFER_ESCAPE_PHRASES) failed: %v", err)
	}
	matcher := escCfg.BargeConfig().EscapeMatcher
	if matcher == nil || !matcher("stop.") || !matcher("Wait") || matcher("no problem") || matcher("I know") {
		t.Fatalf("unexpected EscapeMatcher behavior for phrases=%v", escCfg.BargeIn.EscapePhrases)
	}
	escEnv["VOXFLOW_BARGE_ESCAPE_PHRASES"] = "cancel"
	escCfg2, err := Load("", mapGetter(escEnv))
	if err != nil {
		t.Fatalf("Load(VOXFLOW_BARGE_ESCAPE_PHRASES) failed: %v", err)
	}
	matcher2 := escCfg2.BargeConfig().EscapeMatcher
	if matcher2 == nil || !matcher2("cancel") || matcher2("stop") {
		t.Fatalf("VOXFLOW_BARGE_ESCAPE_PHRASES should override INFER_ESCAPE_PHRASES, got %v", escCfg2.BargeIn.EscapePhrases)
	}
	escEnv["VOXFLOW_BARGE_ESCAPE_PHRASES"] = "none"
	escCfgOff, err := Load("", mapGetter(escEnv))
	if err != nil {
		t.Fatalf("Load(VOXFLOW_BARGE_ESCAPE_PHRASES=none) failed: %v", err)
	}
	if escCfgOff.BargeConfig().EscapeMatcher != nil || len(escCfgOff.BargeIn.EscapePhrases) != 0 {
		t.Fatalf("VOXFLOW_BARGE_ESCAPE_PHRASES=none should disable EscapeMatcher, got %v", escCfgOff.BargeIn.EscapePhrases)
	}

	// Out-of-range responsiveness must fail fast.
	for _, bad := range []string{"-0.1", "1.5", "NaN", "snappy"} {
		env = baseEnv()
		env["VOXFLOW_RESPONSIVENESS"] = bad
		if _, err := Load("", mapGetter(env)); err == nil {
			t.Fatalf("expected error for VOXFLOW_RESPONSIVENESS=%q", bad)
		}
	}
}

func TestPhase3LowLatencyEnvOverridesAndValidation(t *testing.T) {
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
	if cfg.TTS.MaxBufferDelayMs != nil {
		t.Fatalf("MaxBufferDelayMs = %v, want nil", *cfg.TTS.MaxBufferDelayMs)
	}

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
		cfg.Session.FillerDelayMs != 800 || cfg.TTS.MaxBufferDelayMs == nil || *cfg.TTS.MaxBufferDelayMs != 150 {
		t.Fatalf("unexpected overrides: endpoint=%+v session=%+v tts=%+v", cfg.Endpoint, cfg.Session, cfg.TTS)
	}

	// Explicit 0 must produce a non-nil pointer so Cartesia encodes max_buffer_delay_ms=0.
	envZero := baseEnv()
	envZero["CARTESIA_MAX_BUFFER_DELAY_MS"] = "0"
	cfgZero, err := Load("", mapGetter(envZero))
	if err != nil {
		t.Fatalf("Load with explicit 0 max_buffer_delay_ms failed: %v", err)
	}
	if cfgZero.TTS.MaxBufferDelayMs == nil || *cfgZero.TTS.MaxBufferDelayMs != 0 {
		t.Fatalf("expected explicit 0 pointer, got %v", cfgZero.TTS.MaxBufferDelayMs)
	}
	if got := cfg.ExperimentConfig().Endpoint.PPrefetch; got != 0.65 {
		t.Fatalf("ExperimentConfig().Endpoint.PPrefetch = %v, want 0.65", got)
	}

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

func TestAutoStrategyResolution(t *testing.T) {
	// With inference socket configured -> dynamic_prob; missing silero model -> energy.
	env := baseEnv()
	env["VOXFLOW_SILERO_MODEL_PATH"] = "/nonexistent/silero_vad.onnx"
	env["VOXFLOW_INFER_SOCKET"] = "/run/voice/infer.sock"
	cfg, err := Load("", mapGetter(env))
	if err != nil {
		t.Fatalf("Load(auto) failed: %v", err)
	}
	if cfg.VADStrategy() != vad.StrategyEnergy {
		t.Fatalf("VADStrategy = %q, want %q when silero model missing", cfg.VADStrategy(), vad.StrategyEnergy)
	}
	if cfg.EndpointStrategy() != arbiter.StrategyDynamicProb {
		t.Fatalf("EndpointStrategy = %q, want %q when infer socket set", cfg.EndpointStrategy(), arbiter.StrategyDynamicProb)
	}

	// Without inference socket -> dynamic_lexical.
	cfg2, err := Load("", mapGetter(baseEnv()))
	if err != nil {
		t.Fatalf("Load(auto, no socket) failed: %v", err)
	}
	if cfg2.EndpointStrategy() != arbiter.StrategyDynamicLexical {
		t.Fatalf("EndpointStrategy = %q, want %q when infer socket empty", cfg2.EndpointStrategy(), arbiter.StrategyDynamicLexical)
	}
	if cfg2.Server.MaxCalls < 4 {
		t.Fatalf("auto-derived MaxCalls = %d, want >= 4", cfg2.Server.MaxCalls)
	}

	// Sibling infer-bc.sock next to VOXFLOW_INFER_SOCKET is auto-detected without env.
	sockDir := t.TempDir()
	eouSock := filepath.Join(sockDir, "infer.sock")
	bcSock := filepath.Join(sockDir, "infer-bc.sock")
	ln, err := net.Listen("unix", bcSock)
	if err != nil {
		t.Fatalf("listen unix bc socket: %v", err)
	}
	defer func() { _ = ln.Close() }()

	envBC := baseEnv()
	envBC["VOXFLOW_INFER_SOCKET"] = eouSock
	cfgBC, err := Load("", mapGetter(envBC))
	if err != nil {
		t.Fatalf("Load(auto bc socket) failed: %v", err)
	}
	if cfgBC.Inference.BCAddress != bcSock {
		t.Fatalf("Inference.BCAddress = %q, want auto-detected %q", cfgBC.Inference.BCAddress, bcSock)
	}
}

func TestGladiaASRSelection(t *testing.T) {
	env := map[string]string{
		"GLADIA_API_KEY":    "gladia-live-key",
		"OPENAI_API_KEY":    "ok",
		"OPENAI_MODEL":      "gpt-4o-mini",
		"CARTESIA_API_KEY":  "ck",
		"CARTESIA_VOICE_ID": "v1",
	}
	cfg, err := Load("", mapGetter(env))
	if err != nil {
		t.Fatalf("Load(gladia auto) failed: %v", err)
	}
	if cfg.ASR.Provider != "gladia" || cfg.ASR.Model != "solaria-3" || cfg.Session.DefaultLanguage != "multi" {
		t.Fatalf("unexpected gladia config: asr=%+v default_lang=%q", cfg.ASR, cfg.Session.DefaultLanguage)
	}

	bad := map[string]string{
		"VOXFLOW_ASR_PROVIDER": "gladia",
		"OPENAI_API_KEY":       "ok",
		"OPENAI_MODEL":         "gpt-4o-mini",
		"CARTESIA_API_KEY":     "ck",
		"CARTESIA_VOICE_ID":    "v1",
	}
	if _, err := Load("", mapGetter(bad)); err == nil || !strings.Contains(err.Error(), "GLADIA_API_KEY") {
		t.Fatalf("expected missing GLADIA_API_KEY error, got %v", err)
	}
}

func TestTTSRegistrySelection(t *testing.T) {
	// Default auto-detects Cartesia from CARTESIA_API_KEY.
	cfg, err := Load("", mapGetter(baseEnv()))
	if err != nil {
		t.Fatal(err)
	}
	if cfg.TTS.Provider != "cartesia" || cfg.TTS.Model != "sonic-3.6" {
		t.Fatalf("unexpected default TTS: %+v", cfg.TTS)
	}

	// Deepgram TTS reuses DEEPGRAM_API_KEY and needs no Cartesia credentials or voice ID.
	env := map[string]string{
		"DEEPGRAM_API_KEY":     "dg-key",
		"OPENAI_API_KEY":       "oa-key",
		"OPENAI_MODEL":         "gpt-4o-mini",
		"VOXFLOW_TTS_PROVIDER": "deepgram",
	}
	cfg, err = Load("", mapGetter(env))
	if err != nil {
		t.Fatalf("Load(deepgram tts) failed: %v", err)
	}
	if cfg.TTS.Provider != "deepgram" || cfg.TTS.Model != "aura-asteria-en" || cfg.TTS.VoiceID != "aura-asteria-en" || string(cfg.TTS.APIKey) != "dg-key" {
		t.Fatalf("unexpected deepgram TTS config: %+v", cfg.TTS)
	}

	// Unknown TTS provider fails fast.
	env["VOXFLOW_TTS_PROVIDER"] = "unknown_tts"
	if _, err := Load("", mapGetter(env)); err == nil || !strings.Contains(err.Error(), "unknown_tts") {
		t.Fatalf("expected unknown TTS provider error, got %v", err)
	}
}

func TestWebRTCTimeoutConfigAndValidation(t *testing.T) {
	cfg, err := Load("", mapGetter(baseEnv()))
	if err != nil {
		t.Fatalf("default Load failed: %v", err)
	}
	if cfg.WebRTC.DisconnectGraceMs != 12000 || cfg.WebRTC.ConnectTimeoutMs != 15000 {
		t.Fatalf("default WebRTC timeouts = (%d, %d), want (12000, 15000)",
			cfg.WebRTC.DisconnectGraceMs, cfg.WebRTC.ConnectTimeoutMs)
	}

	env := baseEnv()
	env["VOXFLOW_WEBRTC_DISCONNECT_GRACE_MS"] = "8000"
	env["VOXFLOW_WEBRTC_CONNECT_TIMEOUT_MS"] = "20000"
	cfg, err = Load("", mapGetter(env))
	if err != nil {
		t.Fatalf("Load with WebRTC timeout overrides failed: %v", err)
	}
	if cfg.WebRTC.DisconnectGraceMs != 8000 || cfg.WebRTC.ConnectTimeoutMs != 20000 {
		t.Fatalf("overridden WebRTC timeouts = (%d, %d), want (8000, 20000)",
			cfg.WebRTC.DisconnectGraceMs, cfg.WebRTC.ConnectTimeoutMs)
	}

	bad := baseEnv()
	bad["VOXFLOW_WEBRTC_DISCONNECT_GRACE_MS"] = "-1"
	if _, err := Load("", mapGetter(bad)); err == nil {
		t.Fatal("expected error for negative VOXFLOW_WEBRTC_DISCONNECT_GRACE_MS")
	}
	bad = baseEnv()
	bad["VOXFLOW_WEBRTC_CONNECT_TIMEOUT_MS"] = "-1"
	if _, err := Load("", mapGetter(bad)); err == nil {
		t.Fatal("expected error for negative VOXFLOW_WEBRTC_CONNECT_TIMEOUT_MS")
	}
}

func TestTTSFallbackAutoDetectAndOverrides(t *testing.T) {
	// Cartesia primary + Deepgram key present -> auto-detects deepgram as TTS fallback.
	env := baseEnv()
	env["OPENAI_BASE_URL"] = "https://api.deepseek.com/v1"
	cfg, err := Load("", mapGetter(env))
	if err != nil {
		t.Fatalf("Load failed: %v", err)
	}
	if cfg.TTS.Provider != "cartesia" {
		t.Fatalf("primary TTS = %q, want cartesia", cfg.TTS.Provider)
	}
	if cfg.TTS.FallbackProvider != "deepgram" || string(cfg.TTS.FallbackAPIKey) != "dg-secret" {
		t.Fatalf("fallback TTS = %q (key=%q), want deepgram/dg-secret", cfg.TTS.FallbackProvider, cfg.TTS.FallbackAPIKey)
	}

	// Without another TTS vendor key present, no fallback TTS is auto-selected.
	envNoDG := map[string]string{
		"GLADIA_API_KEY":    "gl-secret",
		"OPENAI_API_KEY":    "ds-secret",
		"OPENAI_BASE_URL":   "https://api.deepseek.com/v1",
		"OPENAI_MODEL":      "deepseek-chat",
		"CARTESIA_API_KEY":  "ct-secret",
		"CARTESIA_VOICE_ID": "voice-123",
	}
	cfg, err = Load("", mapGetter(envNoDG))
	if err != nil {
		t.Fatalf("Load(no deepgram) failed: %v", err)
	}
	if cfg.TTS.FallbackProvider != "" {
		t.Fatalf("expected no auto fallback for non-OpenAI gateway, got %q", cfg.TTS.FallbackProvider)
	}

	// Explicit VOXFLOW_TTS_FALLBACK_PROVIDER=none disables fallback.
	envOff := baseEnv()
	envOff["VOXFLOW_TTS_FALLBACK_PROVIDER"] = "none"
	cfg, err = Load("", mapGetter(envOff))
	if err != nil {
		t.Fatalf("Load(fallback=none) failed: %v", err)
	}
	if cfg.TTS.FallbackProvider != "" {
		t.Fatalf("expected empty fallback when disabled, got %q", cfg.TTS.FallbackProvider)
	}
}
