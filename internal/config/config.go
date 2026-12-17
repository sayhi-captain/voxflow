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
	"github.com/sayhi-captain/voxflow/internal/provider/cartesia"
	"github.com/sayhi-captain/voxflow/internal/provider/deepgram"
	"github.com/sayhi-captain/voxflow/internal/provider/openai"
	"github.com/sayhi-captain/voxflow/internal/vad"
)

const DefaultSystemPrompt = "You are Vox, a friendly voice assistant on a phone call. If asked your name, say you are Vox. " +
	"Reply in one to three short spoken sentences. Plain text only: no lists, markdown, emoji or URLs. " +
	"If you did not understand, ask a brief clarifying question. " +
	"When the user clearly wants to end the call (for example saying goodbye, hang up, or that is all), give a brief polite farewell and append [[END_CALL]] at the very end."

// Secret is a credential value that is never serialized to JSON and always
// redacts itself when logged via log/slog.
type Secret string

// LogValue implements slog.LogValuer.
func (Secret) LogValue() slog.Value { return slog.StringValue("[redacted]") }

// Config is the complete runtime configuration for the live server.
type Config struct {
	Server   ServerConfig   `json:"server"`
	Session  SessionConfig  `json:"session"`
	VAD      VADConfig      `json:"vad"`
	Endpoint EndpointConfig `json:"endpoint"`
	Chunker  ChunkerConfig  `json:"chunker"`
	ASR      ASRConfig      `json:"asr"`
	LLM      LLMConfig      `json:"llm"`
	TTS      TTSConfig      `json:"tts"`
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

type SessionConfig struct {
	SystemPrompt            string `json:"system_prompt"`
	DefaultLanguage         string `json:"default_language"`
	MaxHistory              int    `json:"max_history"`
	PostPlaybackEchoGuardMs int    `json:"post_playback_echo_guard_ms"`
	AgentHangupDrainMs      int    `json:"agent_hangup_drain_ms"`
	OtherHangupDrainMs      int    `json:"other_hangup_drain_ms"`
}

type VADConfig struct {
	Strategy       string  `json:"strategy"` // "energy" | "silero" (Phase 1 placeholder)
	MinSpeechMs    int     `json:"min_speech_ms"`
	MinSilenceMs   int     `json:"min_silence_ms"`
	EnergyCenterDB float64 `json:"energy_center_db"`
	EnergySlopeDB  float64 `json:"energy_slope_db"`
	PosThreshold   float32 `json:"pos_threshold"`
	NegThreshold   float32 `json:"neg_threshold"`
	HissZCR        float64 `json:"hiss_zcr"`
	HissLevelDB    float64 `json:"hiss_level_db"`
	HissFactor     float64 `json:"hiss_factor"`
}

type EndpointConfig struct {
	Strategy            string   `json:"strategy"` // "dynamic_lexical" | "fixed" | "smart_turn" (Phase 1 placeholder)
	FixedSilenceMs      int      `json:"fixed_silence_ms"`
	HesitationSilenceMs int      `json:"hesitation_silence_ms"`
	TerminalSilenceMs   int      `json:"terminal_silence_ms"`
	HesitationMaxWords  int      `json:"hesitation_max_words"`
	HesitationWords     []string `json:"hesitation_words"`
	TerminalPhrases     []string `json:"terminal_phrases"`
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
	APIKey  Secret `json:"-"`
	VoiceID string `json:"voice_id"`
	Model   string `json:"model"`
	Version string `json:"version"`
	URL     string `json:"url"`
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
		Session: SessionConfig{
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

	// Server & session
	str("VOXFLOW_ADDR", &cfg.Server.Addr)
	str("VOXFLOW_LOG_LEVEL", &cfg.Server.LogLevel)
	str("VOXFLOW_LOG_FORMAT", &cfg.Server.LogFormat)
	str("VOXFLOW_SYSTEM_PROMPT", &cfg.Session.SystemPrompt)
	str("VOXFLOW_VAD_STRATEGY", &cfg.VAD.Strategy)
	str("VOXFLOW_ENDPOINT_STRATEGY", &cfg.Endpoint.Strategy)

	for _, fn := range []func() error{
		func() error { return num("VOXFLOW_MAX_CALLS", &cfg.Server.MaxCalls) },
		func() error { return num("VOXFLOW_MAX_CALL_MINUTES", &cfg.Server.MaxCallMinutes) },
		func() error { return num("VOXFLOW_MAX_SILENCE_TIMEOUTS", &cfg.Server.MaxSilenceTimeouts) },
		func() error { return num("VOXFLOW_FIXED_SILENCE_MS", &cfg.Endpoint.FixedSilenceMs) },
		func() error { return num("VOXFLOW_HESITATION_SILENCE_MS", &cfg.Endpoint.HesitationSilenceMs) },
		func() error { return num("VOXFLOW_TERMINAL_SILENCE_MS", &cfg.Endpoint.TerminalSilenceMs) },
		func() error { return num("VOXFLOW_MIN_SPEECH_MS", &cfg.VAD.MinSpeechMs) },
		func() error { return num("VOXFLOW_VAD_MIN_SILENCE_MS", &cfg.VAD.MinSilenceMs) },
		func() error { return flt("VOXFLOW_VAD_CENTER_DB", &cfg.VAD.EnergyCenterDB) },
	} {
		if err := fn(); err != nil {
			return err
		}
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
	if _, err := c.NewVADModel(); err != nil {
		errs = append(errs, err)
	}
	if _, err := c.NewEndpoint(); err != nil {
		errs = append(errs, err)
	}
	return errors.Join(errs...)
}

// ExperimentConfig builds the validated experiment.Config snapshot used by the
// call kernel and config hash.
func (c Config) ExperimentConfig() experiment.Config {
	exp := experiment.Default()
	if c.Endpoint.Strategy != "" {
		exp.Endpoint.Arm = c.Endpoint.Strategy
	}
	exp.Endpoint.FixedSilenceMs = c.Endpoint.FixedSilenceMs
	exp.VAD.MinSpeechMs = c.VAD.MinSpeechMs
	exp.VAD.MinSilenceMs = c.VAD.MinSilenceMs
	exp.VAD.EnergyCenterDB = c.VAD.EnergyCenterDB
	exp.VAD.EnergySlopeDB = c.VAD.EnergySlopeDB
	exp.VAD.PosThreshold = c.VAD.PosThreshold
	exp.VAD.NegThreshold = c.VAD.NegThreshold
	exp.Providers.MockRouteMs = 0
	return exp
}

// NewVADModel instantiates the configured VAD Model strategy.
func (c Config) NewVADModel() (vad.Model, error) {
	return vad.NewModel(c.VAD.Strategy, vad.EnergyConfig{
		CenterDB:    c.VAD.EnergyCenterDB,
		SlopeDB:     c.VAD.EnergySlopeDB,
		HissZCR:     c.VAD.HissZCR,
		HissLevelDB: c.VAD.HissLevelDB,
		HissFactor:  c.VAD.HissFactor,
	})
}

// NewEndpoint instantiates the configured Endpoint strategy.
func (c Config) NewEndpoint() (arbiter.Endpoint, error) {
	return arbiter.NewEndpoint(arbiter.EndpointConfig{
		Strategy:          c.Endpoint.Strategy,
		BaseSamples:       clock.MsToSamples(int64(c.Endpoint.FixedSilenceMs)),
		HesitationSamples: clock.MsToSamples(int64(c.Endpoint.HesitationSilenceMs)),
		TerminalSamples:   clock.MsToSamples(int64(c.Endpoint.TerminalSilenceMs)),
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
