// Package experiment holds the session-level experiment configuration. Its
// defaults are design Appendix B; every value is a hypothesis to be
// calibrated in Phases 0-1 and then frozen.
package experiment

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"os"
)

// Supported clock modes, endpoint arms, and locked G1 baseline values.
const (
	ClockRealtime = "realtime"
	ClockVirtual  = "virtual"

	ArmFixed          = "fixed"
	ArmDynamicLexical = "dynamic_lexical"
	ArmDynamicProb    = "dynamic_prob"

	// G1BaselineArm and G1BaselineFixedSilenceMs lock the G1 evaluation baseline
	// per design 4.4 (500 ms fixed silence, never the live 750 ms neutral default).
	G1BaselineArm            = ArmFixed
	G1BaselineFixedSilenceMs = 500
)

// VAD configures voice activity detection parameters.
type VAD struct {
	BlockMs      int     `json:"block_ms"`
	PosThreshold float32 `json:"pos_threshold"`
	NegThreshold float32 `json:"neg_threshold"`
	// MinSilenceMs is the hangover before VADSpeechEnd is declared. The
	// event timestamp is still the acoustic end of the last speech block.
	MinSilenceMs int `json:"min_silence_ms"`
	// MinSpeechMs confirms speech onset (see vad.Config). Omitted when 0 so
	// existing config hashes are unchanged.
	MinSpeechMs int `json:"min_speech_ms,omitempty"`
	// Energy fallback model parameters (sigmoid over block RMS in dBFS).
	EnergyCenterDB float64 `json:"energy_center_db"`
	EnergySlopeDB  float64 `json:"energy_slope_db"`
}

// Endpoint configures turn-endpointing thresholds and probabilities.
type Endpoint struct {
	Arm               string  `json:"arm"`
	FixedSilenceMs    int     `json:"fixed_silence_ms"`
	TTriggerMs        int     `json:"t_trigger_ms"`
	WMinMs            int     `json:"w_min_ms"`
	WMaxMs            int     `json:"w_max_ms"`
	WMaxDigitMs       int     `json:"w_max_digit_ms"`
	PHi               float64 `json:"p_hi"`
	PLo               float64 `json:"p_lo"`
	PPrefetch         float64 `json:"p_prefetch"`
	NoSpeechTimeoutMs int     `json:"no_speech_timeout_ms"`
}

// Barge configures full-duplex barge-in detection and recovery.
type Barge struct {
	Strategy               string  `json:"strategy,omitempty"` // ""|"disabled"|"vad_only"|"two_stage"
	OnsetGateMs            int     `json:"onset_gate_ms"`
	DVerifyMs              int     `json:"d_verify_ms"`
	DLongMs                int     `json:"d_long_ms"`
	TIntMs                 int     `json:"t_int_ms"` // interruption-recall window (7.3)
	FalseInterruptResumeMs int     `json:"false_interrupt_resume_ms,omitempty"`
	BoundaryStartMs        int     `json:"boundary_start_ms,omitempty"`
	BoundaryEndMs          int     `json:"boundary_end_ms,omitempty"`
	AECWarmupMs            int     `json:"aec_warmup_ms,omitempty"`
	BCThreshold            float64 `json:"bc_threshold,omitempty"`
}

// Playout configures outbound audio buffering and fade-out parameters.
type Playout struct {
	SendAheadMs            int `json:"send_ahead_ms"`
	ClientBufferEstimateMs int `json:"client_buffer_estimate_ms"`
	FadeOutMs              int `json:"fade_out_ms"`
}

// Providers selects provider modes and the mock latency model. The defaults
// reproduce the fast-path P50 stage budget of design 5.2: S3=10, S4=5, S5=10.
type Providers struct {
	ASR string `json:"asr"`
	LLM string `json:"llm"`
	TTS string `json:"tts"`

	MockRouteMs         int `json:"mock_route_ms"`           // S3
	MockLLMFirstChunkMs int `json:"mock_llm_first_chunk_ms"` // S4
	MockTTSFirstAudioMs int `json:"mock_tts_first_audio_ms"` // S5
	MockReplyDurationMs int `json:"mock_reply_duration_ms"`  // playout length of the canned reply
}

// Config is the top-level experiment configuration.
type Config struct {
	ExperimentID string    `json:"experiment_id"`
	Language     string    `json:"language"`
	Clock        string    `json:"clock"`
	Seed         int64     `json:"seed"`
	VAD          VAD       `json:"vad"`
	Endpoint     Endpoint  `json:"endpoint"`
	Barge        Barge     `json:"barge"`
	Playout      Playout   `json:"playout"`
	Providers    Providers `json:"providers"`
}

// Default returns the Appendix B defaults with the fixed-silence 500 ms arm.
func Default() Config {
	return Config{
		ExperimentID: "baseline-fixed500",
		Language:     "en-US",
		Clock:        ClockVirtual,
		Seed:         1,
		VAD: VAD{
			BlockMs:        32,
			PosThreshold:   0.5,
			NegThreshold:   0.35,
			MinSilenceMs:   64,
			EnergyCenterDB: -40,
			EnergySlopeDB:  3,
		},
		Endpoint: Endpoint{
			Arm:               ArmFixed,
			FixedSilenceMs:    500,
			TTriggerMs:        128,
			WMinMs:            200,
			WMaxMs:            1500,
			WMaxDigitMs:       2500,
			PHi:               0.8,
			PLo:               0.3,
			PPrefetch:         0.6,
			NoSpeechTimeoutMs: 10000,
		},
		Barge:   Barge{OnsetGateMs: 96, DVerifyMs: 450, DLongMs: 700, TIntMs: 1000},
		Playout: Playout{SendAheadMs: 100, ClientBufferEstimateMs: 150, FadeOutMs: 10},
		Providers: Providers{
			ASR: "mock", LLM: "mock", TTS: "mock",
			MockRouteMs: 10, MockLLMFirstChunkMs: 5, MockTTSFirstAudioMs: 10,
			MockReplyDurationMs: 1500,
		},
	}
}

// Validate rejects configurations the kernel cannot run.
func (c Config) Validate() error {
	var errs []error
	chk := func(ok bool, format string, a ...any) {
		if !ok {
			errs = append(errs, fmt.Errorf(format, a...))
		}
	}
	chk(c.Clock == ClockRealtime || c.Clock == ClockVirtual, "clock must be realtime|virtual, got %q", c.Clock)
	chk(c.VAD.BlockMs == 32, "vad.block_ms must be 32 (512 samples), got %d", c.VAD.BlockMs)
	chk(c.VAD.NegThreshold > 0 && c.VAD.NegThreshold <= c.VAD.PosThreshold && c.VAD.PosThreshold < 1,
		"need 0 < neg_threshold <= pos_threshold < 1")
	chk(c.VAD.MinSpeechMs >= 0, "vad.min_speech_ms must be >= 0")
	chk(c.VAD.MinSilenceMs >= c.VAD.BlockMs, "vad.min_silence_ms must be >= one block")
	chk(c.Endpoint.Arm == ArmFixed || c.Endpoint.Arm == ArmDynamicLexical || c.Endpoint.Arm == ArmDynamicProb,
		"endpoint.arm %q not implemented", c.Endpoint.Arm)
	chk(c.Endpoint.TTriggerMs > 0 && c.Endpoint.TTriggerMs%c.VAD.BlockMs == 0,
		"t_trigger_ms must be a positive multiple of the VAD block")
	chk(c.Endpoint.FixedSilenceMs >= c.Endpoint.TTriggerMs,
		"fixed_silence_ms (%d) must be >= t_trigger_ms (%d)", c.Endpoint.FixedSilenceMs, c.Endpoint.TTriggerMs)
	chk(c.Endpoint.WMinMs > 0 && c.Endpoint.WMinMs <= c.Endpoint.WMaxMs, "need 0 < w_min <= w_max")
	chk(c.Endpoint.PLo < c.Endpoint.PHi, "p_lo must be < p_hi")
	chk(c.Endpoint.NoSpeechTimeoutMs > 0, "no_speech_timeout_ms must be positive")
	chk(c.Providers.MockReplyDurationMs > 0, "mock_reply_duration_ms must be positive")
	return errors.Join(errs...)
}

// Hash is the SHA-256 of the canonical JSON encoding (struct field order is
// fixed, so it is stable across runs).
func (c Config) Hash() string {
	b, _ := json.Marshal(c)
	sum := sha256.Sum256(b)
	return hex.EncodeToString(sum[:])
}

// Load reads a JSON config; unspecified fields keep their defaults.
func Load(path string) (Config, error) {
	c := Default()
	b, err := os.ReadFile(path)
	if err != nil {
		return c, err
	}
	dec := json.NewDecoder(bytesReader(b))
	dec.DisallowUnknownFields()
	if err := dec.Decode(&c); err != nil {
		return c, fmt.Errorf("%s: %w", path, err)
	}
	return c, c.Validate()
}
