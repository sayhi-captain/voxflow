// Package config implements layered, typed, fail-fast configuration loading
// for voxflow following Go standard-library and 12-Factor best practices:
//
//  1. Compiled-in defaults (Default)
//  2. Optional JSON config file (-config or VOXFLOW_CONFIG, strict unknown-field check)
//  3. Environment variable overrides (highest precedence; secrets stay env-only)
//  4. Host capability auto-detection (resolveAuto)
//  5. Startup validation (Validate)
package config

import (
	"bytes"
	"encoding/json"
	"fmt"
	"log/slog"
	"os"
	"strings"
)

// DefaultSystemPrompt is the built-in system prompt used when none is configured.
const DefaultSystemPrompt = "You are Vox, a friendly voice assistant on a phone call. If asked your name, say you are Vox. " +
	"Reply in one to three short spoken sentences. Plain text only: no lists, markdown, emoji or URLs. " +
	"If you did not understand, ask a brief clarifying question. " +
	"Always finish your sentences completely; never trail off with ellipsis or stop mid-sentence. " +
	"When the user wants to end the call (for example saying goodbye, bye-bye, hang up, or that is all) or whenever you give a closing farewell, give a brief polite farewell and ALWAYS append [[END_CALL]] at the very end."

// Secret is a credential value that is never serialized to JSON and always
// redacts itself when logged via log/slog.
type Secret string

// LogValue implements slog.LogValuer.
func (Secret) LogValue() slog.Value { return slog.StringValue("[redacted]") }

// Config is the complete runtime configuration for the live server.
// VAD, endpointing, and barge-in strategies are resolved automatically at load
// time rather than exposed as manual enums.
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

	// Resolved internal strategy names populated by resolveAuto.
	vadStrategy      string
	endpointStrategy string
}

// WebRTCConfig holds WebRTC transport and ICE/TURN settings.
type WebRTCConfig struct {
	Port                 int      `json:"port"`
	NAT1To1IP            string   `json:"nat_1to1_ip,omitempty"`
	ICEServers           []string `json:"ice_servers,omitempty"`
	TURNUsername         string   `json:"turn_username,omitempty"`
	TURNCredential       Secret   `json:"-"`
	TURNSharedSecret     Secret   `json:"-"`
	TURNCredentialTTLSec int      `json:"turn_credential_ttl_sec,omitempty"`
	DisconnectGraceMs    int      `json:"disconnect_grace_ms,omitempty"`
	ConnectTimeoutMs     int      `json:"connect_timeout_ms,omitempty"`
}

// BargeInConfig holds full-duplex barge-in and echo-gate settings.
type BargeInConfig struct {
	OnsetGateMs            int      `json:"onset_gate_ms"`
	DVerifyMs              int      `json:"d_verify_ms"`
	DLongMs                int      `json:"d_long_ms"`
	FalseInterruptResumeMs int      `json:"false_interrupt_resume_ms"`
	BoundaryStartMs        int      `json:"boundary_start_ms"`
	BoundaryEndMs          int      `json:"boundary_end_ms"`
	AECWarmupMs            int      `json:"aec_warmup_ms"`
	EchoEnergyFloorDB      float64  `json:"echo_energy_floor_db"`
	BCThreshold            float64  `json:"bc_threshold"`
	DuckGain               float64  `json:"duck_gain"`
	DuckRampMs             int      `json:"duck_ramp_ms"`
	FadeOutMs              int      `json:"fade_out_ms"`
	EscapePhrases          []string `json:"escape_phrases,omitempty"`
}

// ServerConfig holds HTTP server, call-limit, shutdown, and logging settings.
type ServerConfig struct {
	Addr                string `json:"addr"`
	Token               Secret `json:"-"`
	MaxCalls            int    `json:"max_calls"`
	MaxCallMinutes      int    `json:"max_call_minutes"`
	MaxSilenceTimeouts  int    `json:"max_silence_timeouts"`
	ReadHeaderTimeoutMs int    `json:"read_header_timeout_ms"`
	PreStopDelayMs      int    `json:"pre_stop_delay_ms,omitempty"`
	ShutdownTimeoutMs   int    `json:"shutdown_timeout_ms"`
	DrainTimeoutMs      int    `json:"drain_timeout_ms,omitempty"`
	LogLevel            string `json:"log_level"`
	LogFormat           string `json:"log_format"`
}

// SessionConfig holds per-call conversation and hangup behavior settings.
type SessionConfig struct {
	Responsiveness          *float64 `json:"responsiveness,omitempty"` // continuous [0.0=patient, 1.0=snappy]
	SystemPrompt            string   `json:"system_prompt"`
	DefaultLanguage         string   `json:"default_language"`
	MaxHistory              int      `json:"max_history"`
	PostPlaybackEchoGuardMs int      `json:"post_playback_echo_guard_ms"`
	AgentHangupDrainMs      int      `json:"agent_hangup_drain_ms"`
	OtherHangupDrainMs      int      `json:"other_hangup_drain_ms"`
	FillerDelayMs           int      `json:"filler_delay_ms,omitempty"`
	FillerDir               string   `json:"filler_dir,omitempty"`
}

// VADConfig holds voice activity detection model and threshold settings.
type VADConfig struct {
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

// EndpointConfig holds turn-endpointing silence window and EOU threshold settings.
type EndpointConfig struct {
	FixedSilenceMs     int      `json:"fixed_silence_ms"`
	TerminalSilenceMs  int      `json:"terminal_silence_ms"`
	HesitationMaxWords int      `json:"hesitation_max_words"`
	HesitationWords    []string `json:"hesitation_words,omitempty"`
	TerminalPhrases    []string `json:"terminal_phrases,omitempty"`
	WMinMs             int      `json:"w_min_ms,omitempty"`
	WMaxMs             int      `json:"w_max_ms,omitempty"`
	WMaxDigitMs        int      `json:"w_max_digit_ms,omitempty"`
	PHi                float64  `json:"p_hi,omitempty"`
	PLo                float64  `json:"p_lo,omitempty"`
	EnablePrefetch     bool     `json:"enable_prefetch,omitempty"`
	PPrefetch          float64  `json:"p_prefetch,omitempty"`
}

// ChunkerConfig holds LLM-to-TTS streaming text chunking thresholds.
type ChunkerConfig struct {
	MinSentence        int `json:"min_sentence"`
	MinSentenceCJK     int `json:"min_sentence_cjk"`
	FirstClause        int `json:"first_clause"`
	FirstClauseCJK     int `json:"first_clause_cjk"`
	FirstChunkMaxWords int `json:"first_chunk_max_words"`
	FirstChunkMinRunes int `json:"first_chunk_min_runes"`
	MaxUnflushed       int `json:"max_unflushed"`
}

// ASRConfig holds primary and fallback speech-recognition provider settings.
type ASRConfig struct {
	Provider         string `json:"provider,omitempty"`
	APIKey           Secret `json:"-"`
	Model            string `json:"model,omitempty"`
	Language         string `json:"language,omitempty"`
	URL              string `json:"url,omitempty"`
	FallbackProvider string `json:"fallback_provider,omitempty"`
	FallbackAPIKey   Secret `json:"-"`
	FallbackModel    string `json:"fallback_model,omitempty"`
	FallbackURL      string `json:"fallback_url,omitempty"`
}

// LLMConfig holds primary and fallback language model provider settings.
type LLMConfig struct {
	APIKey           Secret         `json:"-"`
	Model            string         `json:"model"`
	BaseURL          string         `json:"base_url"`
	Provider         string         `json:"provider,omitempty"`
	EnableThinking   bool           `json:"enable_thinking"`
	AllowCompression bool           `json:"allow_compression"`
	ExtraBody        map[string]any `json:"extra_body,omitempty"`
	FallbackProvider string         `json:"fallback_provider,omitempty"`
	FallbackAPIKey   Secret         `json:"-"`
	FallbackModel    string         `json:"fallback_model,omitempty"`
	FallbackBaseURL  string         `json:"fallback_base_url,omitempty"`
}

// TTSConfig holds primary and fallback text-to-speech provider settings.
type TTSConfig struct {
	Provider         string `json:"provider,omitempty"`
	APIKey           Secret `json:"-"`
	VoiceID          string `json:"voice_id,omitempty"`
	Model            string `json:"model,omitempty"`
	Version          string `json:"version,omitempty"`
	URL              string `json:"url,omitempty"`
	MaxBufferDelayMs *int   `json:"max_buffer_delay_ms,omitempty"`
	FallbackProvider string `json:"fallback_provider,omitempty"`
	FallbackAPIKey   Secret `json:"-"`
	FallbackVoiceID  string `json:"fallback_voice_id,omitempty"`
	FallbackModel    string `json:"fallback_model,omitempty"`
	FallbackURL      string `json:"fallback_url,omitempty"`
}

// InferenceConfig holds sidecar inference worker connection settings.
type InferenceConfig struct {
	SocketPath   string `json:"socket_path,omitempty"` // unix socket path or host:port
	BCAddress    string `json:"bc_address,omitempty"`  // optional dedicated backchannel endpoint
	TimeoutMs    int    `json:"timeout_ms,omitempty"`
	MaxIdleConns int    `json:"max_idle_conns,omitempty"` // per-transport HTTP keep-alive pool size
}

// Load layers Default() -> optional JSON file -> environment variables ->
// host auto-detection -> Validate(). Pass os.Getenv in production or a fake
// lookup function in unit tests.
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
	cfg.resolveAuto()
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
