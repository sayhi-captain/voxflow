// Package config implements layered, typed, fail-fast configuration loading
// for voxflow following Go standard-library and 12-Factor best practices:
//
//  1. Compiled-in defaults (Default)
//  2. Optional JSON config file (-config or VOXFLOW_CONFIG, strict unknown-field check)
//  3. Environment variable overrides (highest precedence; secrets stay env-only)
//  4. Startup validation (Validate)
package config

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"os"
	"strconv"
	"strings"
	"time"

	"github.com/sayhi-captain/voxflow/internal/arbiter"
	"github.com/sayhi-captain/voxflow/internal/chunker"
	"github.com/sayhi-captain/voxflow/internal/clock"
	"github.com/sayhi-captain/voxflow/internal/experiment"
	"github.com/sayhi-captain/voxflow/internal/inference"
	"github.com/sayhi-captain/voxflow/internal/provider"
	"github.com/sayhi-captain/voxflow/internal/provider/cartesia"
	"github.com/sayhi-captain/voxflow/internal/provider/deepgram"
	"github.com/sayhi-captain/voxflow/internal/provider/openai"
	"github.com/sayhi-captain/voxflow/internal/vad"
)

const DefaultSystemPrompt = "You are Vox, a friendly voice assistant on a phone call. If asked your name, say you are Vox. " +
	"Reply in one to three short spoken sentences. Plain text only: no lists, markdown, emoji or URLs. " +
	"If you did not understand, ask a brief clarifying question. " +
	"If an earlier assistant message ends with \"... [interrupted]\", that only indicates the user spoke over you; never output \"[interrupted]\" yourself. " +
	"When the user clearly wants to end the call (for example saying goodbye, hang up, or that is all), give a brief polite farewell and append [[END_CALL]] at the very end."

// Secret is a credential value that is never serialized to JSON and always
// redacts itself when logged via log/slog.
type Secret string

// LogValue implements slog.LogValuer.
func (Secret) LogValue() slog.Value { return slog.StringValue("[redacted]") }

// Config is the complete runtime configuration for the live server.
type Config struct {
	Server    ServerConfig    `json:"server"`
	WebRTC    WebRTCConfig    `json:"webrtc"`
	Session   SessionConfig   `json:"session"`
	VAD       VADConfig       `json:"vad"`
	Endpoint  EndpointConfig  `json:"endpoint"`
	BargeIn   BargeInConfig   `json:"barge_in"`
	Chunker   ChunkerConfig   `json:"chunker"`
	ASR       ASRConfig       `json:"asr"`
	LLM       LLMConfig       `json:"llm"`
	TTS       TTSConfig       `json:"tts"`
	Inference InferenceConfig `json:"inference"`
}

type WebRTCConfig struct {
	Port       int      `json:"port"`
	NAT1To1IP  string   `json:"nat_1to1_ip,omitempty"`
	ICEServers []string `json:"ice_servers,omitempty"`
}

type BargeInConfig struct {
	Strategy               string  `json:"strategy"` // "disabled" | "vad_only" | "two_stage"
	OnsetGateMs            int     `json:"onset_gate_ms"`
	DVerifyMs              int     `json:"d_verify_ms"`
	DLongMs                int     `json:"d_long_ms"`
	FalseInterruptResumeMs int     `json:"false_interrupt_resume_ms"`
	BoundaryStartMs        int     `json:"boundary_start_ms"`
	BoundaryEndMs          int     `json:"boundary_end_ms"`
	AECWarmupMs            int     `json:"aec_warmup_ms"`
	EchoEnergyFloorDB      float64 `json:"echo_energy_floor_db"`
	BCThreshold            float64 `json:"bc_threshold"`
	DuckGain               float64 `json:"duck_gain"`
	DuckRampMs             int     `json:"duck_ramp_ms"`
	FadeOutMs              int     `json:"fade_out_ms"`
}

type ServerConfig struct {
	Addr                string `json:"addr"`
	Token               Secret `json:"-"`
	MaxCalls            int    `json:"max_calls"`
	MaxCallMinutes      int    `json:"max_call_minutes"`
	MaxSilenceTimeouts  int    `json:"max_silence_timeouts"`
	ReadHeaderTimeoutMs int    `json:"read_header_timeout_ms"`
	ShutdownTimeoutMs   int    `json:"shutdown_timeout_ms"`
	LogLevel            string `json:"log_level"`
	LogFormat           string `json:"log_format"`
}

// Interaction profile names for SessionConfig.Profile.
const (
	ProfileBalanced = "balanced"
	ProfileSnappy   = "snappy"
	ProfilePatient  = "patient"
)

type SessionConfig struct {
	Profile                 string `json:"profile,omitempty"`
	SystemPrompt            string `json:"system_prompt"`
	DefaultLanguage         string `json:"default_language"`
	MaxHistory              int    `json:"max_history"`
	PostPlaybackEchoGuardMs int    `json:"post_playback_echo_guard_ms"`
	AgentHangupDrainMs      int    `json:"agent_hangup_drain_ms"`
	OtherHangupDrainMs      int    `json:"other_hangup_drain_ms"`
	FillerDelayMs           int    `json:"filler_delay_ms,omitempty"`
}

type VADConfig struct {
	Strategy        string  `json:"strategy"` // "energy" | "silero"
	SileroModelPath string  `json:"silero_model_path,omitempty"`
	MinSpeechMs     int     `json:"min_speech_ms"`
	MinSilenceMs    int     `json:"min_silence_ms"`
	EnergyCenterDB  float64 `json:"energy_center_db"`
	EnergySlopeDB   float64 `json:"energy_slope_db"`
	PosThreshold    float32 `json:"pos_threshold"`
	NegThreshold    float32 `json:"neg_threshold"`
	HissZCR         float64 `json:"hiss_zcr"`
	HissLevelDB     float64 `json:"hiss_level_db"`
	HissFactor      float64 `json:"hiss_factor"`
}

type EndpointConfig struct {
	Strategy            string   `json:"strategy"` // "dynamic_lexical" | "fixed" | "dynamic_prob"
	FixedSilenceMs      int      `json:"fixed_silence_ms"`
	HesitationSilenceMs int      `json:"hesitation_silence_ms"`
	TerminalSilenceMs   int      `json:"terminal_silence_ms"`
	HesitationMaxWords  int      `json:"hesitation_max_words"`
	HesitationWords     []string `json:"hesitation_words"`
	TerminalPhrases     []string `json:"terminal_phrases"`
	WMinMs              int      `json:"w_min_ms,omitempty"`
	WMaxMs              int      `json:"w_max_ms,omitempty"`
	WMaxDigitMs         int      `json:"w_max_digit_ms,omitempty"`
	PHi                 float64  `json:"p_hi,omitempty"`
	PLo                 float64  `json:"p_lo,omitempty"`
	EnablePrefetch      bool     `json:"enable_prefetch,omitempty"`
	PPrefetch           float64  `json:"p_prefetch,omitempty"`
}

type ChunkerConfig struct {
	MinSentence        int `json:"min_sentence"`
	MinSentenceCJK     int `json:"min_sentence_cjk"`
	FirstClause        int `json:"first_clause"`
	FirstClauseCJK     int `json:"first_clause_cjk"`
	FirstChunkMaxWords int `json:"first_chunk_max_words"`
	FirstChunkMinRunes int `json:"first_chunk_min_runes"`
	MaxUnflushed       int `json:"max_unflushed"`
}

type ASRConfig struct {
	APIKey   Secret `json:"-"`
	Model    string `json:"model"`
	Language string `json:"language"`
	URL      string `json:"url"`
}

type LLMConfig struct {
	APIKey           Secret         `json:"-"`
	Model            string         `json:"model"`
	BaseURL          string         `json:"base_url"`
	Provider         string         `json:"provider"`
	EnableThinking   bool           `json:"enable_thinking"`
	AllowCompression bool           `json:"allow_compression"`
	ExtraBody        map[string]any `json:"extra_body,omitempty"`
}

type TTSConfig struct {
	APIKey           Secret `json:"-"`
	VoiceID          string `json:"voice_id"`
	Model            string `json:"model"`
	Version          string `json:"version"`
	URL              string `json:"url"`
	MaxBufferDelayMs int    `json:"max_buffer_delay_ms,omitempty"`
}

type InferenceConfig struct {
	SocketPath   string `json:"socket_path,omitempty"` // unix socket path or host:port
	TimeoutMs    int    `json:"timeout_ms,omitempty"`
	Model        string `json:"model,omitempty"`
	ModelVersion string `json:"model_version,omitempty"`
}

// Default returns the baseline live-server configuration with sensible
// defaults for all non-secret parameters.
func Default() Config {
	exp := experiment.Default()
	return Config{
		Server: ServerConfig{
			Addr:                "127.0.0.1:8080",
			MaxCalls:            2,
			MaxCallMinutes:      10,
			MaxSilenceTimeouts:  3,
			ReadHeaderTimeoutMs: 10000,
			ShutdownTimeoutMs:   5000,
			LogLevel:            "info",
			LogFormat:           "text",
		},
		WebRTC: WebRTCConfig{
			Port: 8081,
		},
		Session: SessionConfig{
			Profile:                 ProfileBalanced,
			SystemPrompt:            DefaultSystemPrompt,
			DefaultLanguage:         "en-US",
			MaxHistory:              24,
			PostPlaybackEchoGuardMs: 700,
			AgentHangupDrainMs:      650,
			OtherHangupDrainMs:      150,
		},
		VAD: VADConfig{
			Strategy:       vad.StrategyEnergy,
			MinSpeechMs:    128,
			MinSilenceMs:   224,
			EnergyCenterDB: -28,
			EnergySlopeDB:  exp.VAD.EnergySlopeDB,
			PosThreshold:   exp.VAD.PosThreshold,
			NegThreshold:   exp.VAD.NegThreshold,
			HissZCR:        vad.DefaultHissZCR,
			HissLevelDB:    vad.DefaultHissLevelDB,
			HissFactor:     vad.DefaultHissFactor,
		},
		Endpoint: EndpointConfig{
			Strategy:            arbiter.StrategyDynamicLexical,
			FixedSilenceMs:      750,
			HesitationSilenceMs: 1200,
			TerminalSilenceMs:   450,
			HesitationMaxWords:  2,
			HesitationWords:     arbiter.DefaultHesitationWords(),
			TerminalPhrases:     arbiter.DefaultTerminalPhrases(),
			WMinMs:              200,
			WMaxMs:              1200,
			WMaxDigitMs:         exp.Endpoint.WMaxDigitMs,
			PHi:                 0.85,
			PLo:                 0.45,
			PPrefetch:           exp.Endpoint.PPrefetch,
		},
		BargeIn: BargeInConfig{
			Strategy:               arbiter.BargeTwoStage,
			OnsetGateMs:            80,
			DVerifyMs:              250,
			DLongMs:                500,
			FalseInterruptResumeMs: 500,
			BoundaryStartMs:        500,
			BoundaryEndMs:          800,
			AECWarmupMs:            0,
			EchoEnergyFloorDB:      -32.0,
			BCThreshold:            0.75,
			DuckGain:               0.02,
			DuckRampMs:             20,
			FadeOutMs:              exp.Playout.FadeOutMs,
		},
		Chunker: ChunkerConfig{
			MinSentence:        chunker.DefaultMinSentence,
			MinSentenceCJK:     chunker.DefaultMinSentenceCJK,
			FirstClause:        chunker.DefaultFirstClause,
			FirstClauseCJK:     chunker.DefaultFirstClauseCJK,
			FirstChunkMaxWords: chunker.DefaultFirstChunkMaxWords,
			FirstChunkMinRunes: chunker.DefaultFirstChunkMinRunes,
			MaxUnflushed:       chunker.DefaultMaxUnflushed,
		},
		ASR: ASRConfig{
			Model:    "nova-3",
			Language: "en-US",
			URL:      deepgram.DefaultURL,
		},
		LLM: LLMConfig{
			BaseURL: openai.DefaultBaseURL,
		},
		TTS: TTSConfig{
			Model:   "sonic-3",
			Version: cartesia.DefaultVersion,
			URL:     cartesia.DefaultURL,
		},
		Inference: InferenceConfig{
			TimeoutMs: 0, // 0 = auto-calibrate from worker /healthz warmup (fallback 500 ms)
		},
	}
}

// Load layers Default() -> optional JSON file -> environment variables -> Validate().
// Pass os.Getenv in production or a fake lookup function in unit tests.
func Load(filePath string, getenv func(string) string) (Config, error) {
	if getenv == nil {
		getenv = os.Getenv
	}
	cfg := Default()

	if strings.TrimSpace(filePath) == "" {
		filePath = strings.TrimSpace(getenv("VOXFLOW_CONFIG"))
	}
	if filePath != "" {
		if err := loadJSONFile(filePath, &cfg); err != nil {
			return Config{}, err
		}
	}
	if err := applyEnv(&cfg, getenv); err != nil {
		return Config{}, err
	}
	if err := cfg.Validate(); err != nil {
		return Config{}, err
	}
	return cfg, nil
}

func loadJSONFile(path string, dst *Config) error {
	b, err := os.ReadFile(path)
	if err != nil {
		return fmt.Errorf("config file %s: %w", path, err)
	}
	dec := json.NewDecoder(bytes.NewReader(b))
	dec.DisallowUnknownFields()
	if err := dec.Decode(dst); err != nil {
		return fmt.Errorf("config file %s: %w", path, err)
	}
	return nil
}

func applyEnv(cfg *Config, getenv func(string) string) error {
	str := func(key string, dst *string) {
		if v := strings.TrimSpace(getenv(key)); v != "" {
			*dst = v
		}
	}
	sec := func(key string, dst *Secret) {
		if v := strings.TrimSpace(getenv(key)); v != "" {
			*dst = Secret(v)
		}
	}
	num := func(key string, dst *int) error {
		v := strings.TrimSpace(getenv(key))
		if v == "" {
			return nil
		}
		n, err := strconv.Atoi(v)
		if err != nil {
			return fmt.Errorf("%s: %w", key, err)
		}
		*dst = n
		return nil
	}
	flt := func(key string, dst *float64) error {
		v := strings.TrimSpace(getenv(key))
		if v == "" {
			return nil
		}
		n, err := strconv.ParseFloat(v, 64)
		if err != nil {
			return fmt.Errorf("%s: %w", key, err)
		}
		*dst = n
		return nil
	}
	flag := func(key string, dst *bool) {
		if v := strings.TrimSpace(getenv(key)); v != "" {
			*dst = strings.EqualFold(v, "true") || v == "1"
		}
	}

	// Secrets & provider credentials
	sec("DEEPGRAM_API_KEY", &cfg.ASR.APIKey)
	sec("OPENAI_API_KEY", &cfg.LLM.APIKey)
	sec("CARTESIA_API_KEY", &cfg.TTS.APIKey)
	sec("VOXFLOW_TOKEN", &cfg.Server.Token)

	// Provider settings
	str("DEEPGRAM_MODEL", &cfg.ASR.Model)
	str("DEEPGRAM_LANGUAGE", &cfg.ASR.Language)
	str("DEEPGRAM_LANGUAGE", &cfg.Session.DefaultLanguage)
	str("DEEPGRAM_URL", &cfg.ASR.URL)

	str("OPENAI_MODEL", &cfg.LLM.Model)
	str("OPENAI_BASE_URL", &cfg.LLM.BaseURL)
	str("OPENAI_PROVIDER", &cfg.LLM.Provider)
	flag("OPENAI_ENABLE_THINKING", &cfg.LLM.EnableThinking)
	flag("OPENAI_ALLOW_COMPRESSION", &cfg.LLM.AllowCompression)
	if raw := strings.TrimSpace(getenv("OPENAI_EXTRA_BODY")); raw != "" {
		var m map[string]any
		if err := json.Unmarshal([]byte(raw), &m); err != nil {
			return fmt.Errorf("OPENAI_EXTRA_BODY: %w", err)
		}
		cfg.LLM.ExtraBody = m
	}

	str("CARTESIA_VOICE_ID", &cfg.TTS.VoiceID)
	str("CARTESIA_MODEL", &cfg.TTS.Model)
	str("CARTESIA_VERSION", &cfg.TTS.Version)
	str("CARTESIA_URL", &cfg.TTS.URL)
	flag("VOXFLOW_ENABLE_PREFETCH", &cfg.Endpoint.EnablePrefetch)

	// Server & session
	str("VOXFLOW_ADDR", &cfg.Server.Addr)
	str("VOXFLOW_LOG_LEVEL", &cfg.Server.LogLevel)
	str("VOXFLOW_LOG_FORMAT", &cfg.Server.LogFormat)
	if p := strings.ToLower(strings.TrimSpace(getenv("VOXFLOW_PROFILE"))); p != "" {
		cfg.Session.Profile = p
		if err := applyProfile(cfg, p); err != nil {
			return err
		}
	}
	str("VOXFLOW_SYSTEM_PROMPT", &cfg.Session.SystemPrompt)
	str("VOXFLOW_VAD_STRATEGY", &cfg.VAD.Strategy)
	str("VOXFLOW_ENDPOINT_STRATEGY", &cfg.Endpoint.Strategy)
	str("VOXFLOW_BARGE_IN_STRATEGY", &cfg.BargeIn.Strategy)
	str("VOXFLOW_SILERO_MODEL_PATH", &cfg.VAD.SileroModelPath)
	str("VOXFLOW_INFER_SOCKET", &cfg.Inference.SocketPath)
	str("VOXFLOW_INFER_MODEL", &cfg.Inference.Model)
	str("VOXFLOW_INFER_MODEL_VERSION", &cfg.Inference.ModelVersion)
	str("VOXFLOW_WEBRTC_NAT_1TO1_IP", &cfg.WebRTC.NAT1To1IP)
	if raw := strings.TrimSpace(getenv("VOXFLOW_WEBRTC_ICE_SERVERS")); raw != "" {
		var list []string
		for _, item := range strings.Split(raw, ",") {
			if s := strings.TrimSpace(item); s != "" {
				list = append(list, s)
			}
		}
		cfg.WebRTC.ICEServers = list
	}

	for _, fn := range []func() error{
		func() error { return num("VOXFLOW_WEBRTC_PORT", &cfg.WebRTC.Port) },
		func() error { return num("VOXFLOW_MAX_CALLS", &cfg.Server.MaxCalls) },
		func() error { return num("VOXFLOW_MAX_CALL_MINUTES", &cfg.Server.MaxCallMinutes) },
		func() error { return num("VOXFLOW_MAX_SILENCE_TIMEOUTS", &cfg.Server.MaxSilenceTimeouts) },
		func() error { return num("VOXFLOW_FIXED_SILENCE_MS", &cfg.Endpoint.FixedSilenceMs) },
		func() error { return num("VOXFLOW_HESITATION_SILENCE_MS", &cfg.Endpoint.HesitationSilenceMs) },
		func() error { return num("VOXFLOW_TERMINAL_SILENCE_MS", &cfg.Endpoint.TerminalSilenceMs) },
		func() error { return num("VOXFLOW_MIN_SPEECH_MS", &cfg.VAD.MinSpeechMs) },
		func() error { return num("VOXFLOW_VAD_MIN_SILENCE_MS", &cfg.VAD.MinSilenceMs) },
		func() error { return flt("VOXFLOW_VAD_CENTER_DB", &cfg.VAD.EnergyCenterDB) },
		func() error {
			var v float64
			if err := flt("VOXFLOW_VAD_POS_THRESHOLD", &v); err != nil {
				return err
			}
			if v > 0 {
				cfg.VAD.PosThreshold = float32(v)
			}
			return nil
		},
		func() error {
			var v float64
			if err := flt("VOXFLOW_VAD_NEG_THRESHOLD", &v); err != nil {
				return err
			}
			if v > 0 {
				cfg.VAD.NegThreshold = float32(v)
			}
			return nil
		},
		func() error { return num("VOXFLOW_INFER_TIMEOUT_MS", &cfg.Inference.TimeoutMs) },
		func() error { return num("VOXFLOW_W_MIN_MS", &cfg.Endpoint.WMinMs) },
		func() error { return num("VOXFLOW_W_MAX_MS", &cfg.Endpoint.WMaxMs) },
		func() error { return num("VOXFLOW_W_MAX_DIGIT_MS", &cfg.Endpoint.WMaxDigitMs) },
		func() error { return flt("VOXFLOW_P_HI", &cfg.Endpoint.PHi) },
		func() error { return flt("VOXFLOW_P_LO", &cfg.Endpoint.PLo) },
		func() error { return flt("VOXFLOW_P_PREFETCH", &cfg.Endpoint.PPrefetch) },
		func() error { return num("VOXFLOW_FILLER_DELAY_MS", &cfg.Session.FillerDelayMs) },
		func() error { return num("CARTESIA_MAX_BUFFER_DELAY_MS", &cfg.TTS.MaxBufferDelayMs) },
		func() error { return num("VOXFLOW_BARGE_ONSET_GATE_MS", &cfg.BargeIn.OnsetGateMs) },
		func() error { return num("VOXFLOW_BARGE_D_VERIFY_MS", &cfg.BargeIn.DVerifyMs) },
		func() error { return num("VOXFLOW_BARGE_D_LONG_MS", &cfg.BargeIn.DLongMs) },
		func() error { return num("VOXFLOW_BARGE_FALSE_RESUME_MS", &cfg.BargeIn.FalseInterruptResumeMs) },
		func() error { return num("VOXFLOW_BARGE_AEC_WARMUP_MS", &cfg.BargeIn.AECWarmupMs) },
		func() error { return flt("VOXFLOW_BARGE_ECHO_FLOOR_DB", &cfg.BargeIn.EchoEnergyFloorDB) },
		func() error { return flt("VOXFLOW_BARGE_BC_THRESHOLD", &cfg.BargeIn.BCThreshold) },
	} {
		if err := fn(); err != nil {
			return err
		}
	}
	if cfg.Session.Profile != "" && cfg.Session.Profile != ProfileBalanced {
		// Validate JSON-provided profile if not overridden by env.
		switch strings.ToLower(strings.TrimSpace(cfg.Session.Profile)) {
		case ProfileBalanced, ProfileSnappy, ProfilePatient:
		default:
			return fmt.Errorf("session.profile: unknown profile %q (want balanced|snappy|patient)", cfg.Session.Profile)
		}
	}
	return nil
}

func applyProfile(cfg *Config, profile string) error {
	switch strings.ToLower(strings.TrimSpace(profile)) {
	case "", ProfileBalanced:
		cfg.Endpoint.PHi = 0.85
		cfg.Endpoint.PLo = 0.45
		cfg.Endpoint.WMinMs = 200
		cfg.Endpoint.WMaxMs = 1200
		cfg.BargeIn.OnsetGateMs = 80
		cfg.BargeIn.DVerifyMs = 250
		cfg.BargeIn.DLongMs = 500
		cfg.BargeIn.FalseInterruptResumeMs = 500
		cfg.BargeIn.BCThreshold = 0.75
	case ProfileSnappy:
		cfg.Endpoint.PHi = 0.78
		cfg.Endpoint.PLo = 0.35
		cfg.Endpoint.WMinMs = 160
		cfg.Endpoint.WMaxMs = 950
		cfg.BargeIn.OnsetGateMs = 64
		cfg.BargeIn.DVerifyMs = 200
		cfg.BargeIn.DLongMs = 380
		cfg.BargeIn.FalseInterruptResumeMs = 450
		cfg.BargeIn.BCThreshold = 0.82
	case ProfilePatient:
		cfg.Endpoint.PHi = 0.90
		cfg.Endpoint.PLo = 0.55
		cfg.Endpoint.WMinMs = 280
		cfg.Endpoint.WMaxMs = 1600
		cfg.BargeIn.OnsetGateMs = 128
		cfg.BargeIn.DVerifyMs = 350
		cfg.BargeIn.DLongMs = 750
		cfg.BargeIn.FalseInterruptResumeMs = 700
		cfg.BargeIn.BCThreshold = 0.72
	default:
		return fmt.Errorf("VOXFLOW_PROFILE: unknown profile %q (want balanced|snappy|patient)", profile)
	}
	return nil
}

// Validate checks required credentials, numeric bounds, and experiment/strategy
// invariants so misconfigurations fail fast at startup.
func (c Config) Validate() error {
	var missing []string
	if c.ASR.APIKey == "" {
		missing = append(missing, "DEEPGRAM_API_KEY")
	}
	if c.LLM.APIKey == "" {
		missing = append(missing, "OPENAI_API_KEY")
	}
	if c.LLM.Model == "" {
		missing = append(missing, "OPENAI_MODEL")
	}
	if c.TTS.APIKey == "" {
		missing = append(missing, "CARTESIA_API_KEY")
	}
	if c.TTS.VoiceID == "" {
		missing = append(missing, "CARTESIA_VOICE_ID")
	}
	if len(missing) > 0 {
		return fmt.Errorf("missing required configuration: %s", strings.Join(missing, ", "))
	}

	var errs []error
	if err := c.ExperimentConfig().Validate(); err != nil {
		errs = append(errs, err)
	}
	if c.Server.MaxCalls <= 0 {
		errs = append(errs, errors.New("server.max_calls must be positive"))
	}
	if c.Server.MaxCallMinutes <= 0 {
		errs = append(errs, errors.New("server.max_call_minutes must be positive"))
	}
	if c.Server.MaxSilenceTimeouts < 0 {
		errs = append(errs, errors.New("server.max_silence_timeouts must be >= 0"))
	}
	if c.Session.MaxHistory <= 0 {
		errs = append(errs, errors.New("session.max_history must be positive"))
	}
	if c.Session.PostPlaybackEchoGuardMs < 0 {
		errs = append(errs, errors.New("session.post_playback_echo_guard_ms must be >= 0"))
	}
	if c.Session.FillerDelayMs < 0 {
		errs = append(errs, errors.New("session.filler_delay_ms must be >= 0"))
	}
	if c.Endpoint.PPrefetch < 0 || c.Endpoint.PPrefetch > 1 {
		errs = append(errs, errors.New("endpoint.p_prefetch must be in [0, 1]"))
	}
	if c.TTS.MaxBufferDelayMs < 0 {
		errs = append(errs, errors.New("tts.max_buffer_delay_ms must be >= 0"))
	}
	if _, err := c.NewVADModel(); err != nil {
		errs = append(errs, err)
	}
	if _, err := c.NewEndpoint(); err != nil {
		errs = append(errs, err)
	}
	if _, err := c.BargeConfig().Normalize(); err != nil {
		errs = append(errs, err)
	}
	return errors.Join(errs...)
}

// BargeConfig converts BargeInConfig to arbiter.BargeConfig.
func (c Config) BargeConfig() arbiter.BargeConfig {
	return arbiter.BargeConfig{
		Strategy:               c.BargeIn.Strategy,
		OnsetGateMs:            c.BargeIn.OnsetGateMs,
		DVerifyMs:              c.BargeIn.DVerifyMs,
		DLongMs:                c.BargeIn.DLongMs,
		FalseInterruptResumeMs: c.BargeIn.FalseInterruptResumeMs,
		BoundaryStartMs:        c.BargeIn.BoundaryStartMs,
		BoundaryEndMs:          c.BargeIn.BoundaryEndMs,
		AECWarmupMs:            c.BargeIn.AECWarmupMs,
		EchoEnergyFloorDB:      c.BargeIn.EchoEnergyFloorDB,
		BCThreshold:            c.BargeIn.BCThreshold,
		DuckGain:               c.BargeIn.DuckGain,
		DuckRampMs:             c.BargeIn.DuckRampMs,
	}
}

// ExperimentConfig builds the validated experiment.Config snapshot used by the
// call kernel and config hash.
func (c Config) ExperimentConfig() experiment.Config {
	exp := experiment.Default()
	if c.Endpoint.Strategy != "" {
		exp.Endpoint.Arm = c.Endpoint.Strategy
	}
	exp.Endpoint.FixedSilenceMs = c.Endpoint.FixedSilenceMs
	if c.Endpoint.WMinMs > 0 {
		exp.Endpoint.WMinMs = c.Endpoint.WMinMs
	}
	if c.Endpoint.WMaxMs > 0 {
		exp.Endpoint.WMaxMs = c.Endpoint.WMaxMs
	}
	if c.Endpoint.WMaxDigitMs > 0 {
		exp.Endpoint.WMaxDigitMs = c.Endpoint.WMaxDigitMs
	}
	if c.Endpoint.PHi > 0 {
		exp.Endpoint.PHi = c.Endpoint.PHi
	}
	if c.Endpoint.PLo > 0 {
		exp.Endpoint.PLo = c.Endpoint.PLo
	}
	if c.Endpoint.PPrefetch > 0 {
		exp.Endpoint.PPrefetch = c.Endpoint.PPrefetch
	}
	if c.BargeIn.Strategy != "" {
		exp.Barge.Strategy = c.BargeIn.Strategy
	}
	if c.BargeIn.OnsetGateMs > 0 {
		exp.Barge.OnsetGateMs = c.BargeIn.OnsetGateMs
	}
	if c.BargeIn.DVerifyMs > 0 {
		exp.Barge.DVerifyMs = c.BargeIn.DVerifyMs
	}
	if c.BargeIn.DLongMs > 0 {
		exp.Barge.DLongMs = c.BargeIn.DLongMs
	}
	if c.BargeIn.FalseInterruptResumeMs > 0 {
		exp.Barge.FalseInterruptResumeMs = c.BargeIn.FalseInterruptResumeMs
	}
	if c.BargeIn.BoundaryStartMs > 0 {
		exp.Barge.BoundaryStartMs = c.BargeIn.BoundaryStartMs
	}
	if c.BargeIn.BoundaryEndMs > 0 {
		exp.Barge.BoundaryEndMs = c.BargeIn.BoundaryEndMs
	}
	if c.BargeIn.AECWarmupMs > 0 {
		exp.Barge.AECWarmupMs = c.BargeIn.AECWarmupMs
	}
	if c.BargeIn.BCThreshold > 0 {
		exp.Barge.BCThreshold = c.BargeIn.BCThreshold
	}
	if c.BargeIn.FadeOutMs > 0 {
		exp.Playout.FadeOutMs = c.BargeIn.FadeOutMs
	}
	exp.VAD.MinSpeechMs = c.VAD.MinSpeechMs
	exp.VAD.MinSilenceMs = c.VAD.MinSilenceMs
	exp.VAD.EnergyCenterDB = c.VAD.EnergyCenterDB
	exp.VAD.EnergySlopeDB = c.VAD.EnergySlopeDB
	posTh, negTh := c.VAD.PosThreshold, c.VAD.NegThreshold
	if strings.EqualFold(strings.TrimSpace(c.VAD.Strategy), vad.StrategySilero) && posTh == 0.5 && negTh == 0.35 {
		posTh = 0.65
		negTh = 0.45
	}
	exp.VAD.PosThreshold = posTh
	exp.VAD.NegThreshold = negTh
	exp.Providers.MockRouteMs = 0
	return exp
}

// NewVADModel instantiates the configured VAD Model strategy.
func (c Config) NewVADModel() (vad.Model, error) {
	return vad.NewModelWithSilero(c.VAD.Strategy, vad.EnergyConfig{
		CenterDB:    c.VAD.EnergyCenterDB,
		SlopeDB:     c.VAD.EnergySlopeDB,
		HissZCR:     c.VAD.HissZCR,
		HissLevelDB: c.VAD.HissLevelDB,
		HissFactor:  c.VAD.HissFactor,
	}, vad.SileroConfig{
		ModelPath: c.VAD.SileroModelPath,
	})
}

// NewEndpoint instantiates the configured Endpoint strategy.
func (c Config) NewEndpoint() (arbiter.Endpoint, error) {
	return arbiter.NewEndpoint(arbiter.EndpointConfig{
		Strategy:          c.Endpoint.Strategy,
		BaseSamples:       clock.MsToSamples(int64(c.Endpoint.FixedSilenceMs)),
		HesitationSamples: clock.MsToSamples(int64(c.Endpoint.HesitationSilenceMs)),
		TerminalSamples:   clock.MsToSamples(int64(c.Endpoint.TerminalSilenceMs)),
		WMinSamples:       clock.MsToSamples(int64(c.Endpoint.WMinMs)),
		WMaxSamples:       clock.MsToSamples(int64(c.Endpoint.WMaxMs)),
		WMaxDigitSamples:  clock.MsToSamples(int64(c.Endpoint.WMaxDigitMs)),
		PHi:               c.Endpoint.PHi,
		PLo:               c.Endpoint.PLo,
		Lexical: arbiter.LexicalConfig{
			HesitationWords:    c.Endpoint.HesitationWords,
			TerminalPhrases:    c.Endpoint.TerminalPhrases,
			HesitationMaxWords: c.Endpoint.HesitationMaxWords,
		},
	})
}

// ChunkerCfg converts ChunkerConfig to chunker.Config.
func (c Config) ChunkerCfg() chunker.Config {
	return chunker.Config{
		MinSentence:        c.Chunker.MinSentence,
		MinSentenceCJK:     c.Chunker.MinSentenceCJK,
		FirstClause:        c.Chunker.FirstClause,
		FirstClauseCJK:     c.Chunker.FirstClauseCJK,
		FirstChunkMaxWords: c.Chunker.FirstChunkMaxWords,
		FirstChunkMinRunes: c.Chunker.FirstChunkMinRunes,
		MaxUnflushed:       c.Chunker.MaxUnflushed,
	}
}

// ReadHeaderTimeout returns the HTTP server ReadHeaderTimeout.
func (c Config) ReadHeaderTimeout() time.Duration {
	if c.Server.ReadHeaderTimeoutMs <= 0 {
		return 10 * time.Second
	}
	return time.Duration(c.Server.ReadHeaderTimeoutMs) * time.Millisecond
}

// ShutdownTimeout returns the HTTP server graceful Shutdown timeout.
func (c Config) ShutdownTimeout() time.Duration {
	if c.Server.ShutdownTimeoutMs <= 0 {
		return 5 * time.Second
	}
	return time.Duration(c.Server.ShutdownTimeoutMs) * time.Millisecond
}

// NewInferenceClient returns the inference-worker Client when
// inference.socket_path is configured, or nil when disabled.
func (c Config) NewInferenceClient() (*inference.Client, error) {
	sock := strings.TrimSpace(c.Inference.SocketPath)
	if sock == "" {
		return nil, nil
	}
	timeout := time.Duration(c.Inference.TimeoutMs) * time.Millisecond
	if timeout <= 0 {
		timeout = inference.DefaultTimeout
	}
	return inference.NewClient(inference.Config{
		Address:      sock,
		Timeout:      timeout,
		Model:        c.Inference.Model,
		ModelVersion: c.Inference.ModelVersion,
	})
}

// NewTurnPredictor returns an inference-worker TurnPredictor when
// inference.socket_path is configured, or nil when disabled.
func (c Config) NewTurnPredictor() (provider.TurnPredictor, error) {
	cli, err := c.NewInferenceClient()
	if err != nil || cli == nil {
		return nil, err
	}
	return cli, nil
}
