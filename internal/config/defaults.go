package config

import (
	"github.com/sayhi-captain/voxflow/internal/arbiter"
	"github.com/sayhi-captain/voxflow/internal/chunker"
	"github.com/sayhi-captain/voxflow/internal/experiment"
	"github.com/sayhi-captain/voxflow/internal/provider/asrreg"
	"github.com/sayhi-captain/voxflow/internal/provider/openai"
	"github.com/sayhi-captain/voxflow/internal/provider/ttsreg"
	"github.com/sayhi-captain/voxflow/internal/vad"
)

// Default returns the baseline live-server configuration with sensible
// defaults for all non-secret parameters.
func Default() Config {
	exp := experiment.Default()
	asrCfg := ASRConfig{Language: "en-US"}
	if spec, ok := asrreg.Lookup("deepgram"); ok {
		asrCfg.Provider, asrCfg.Model, asrCfg.URL = spec.Name, spec.DefaultModel, spec.DefaultURL
	}
	ttsCfg := TTSConfig{}
	if spec, ok := ttsreg.Lookup("cartesia"); ok {
		ttsCfg.Provider, ttsCfg.Model, ttsCfg.URL = spec.Name, spec.DefaultModel, spec.DefaultURL
	}
	return Config{
		Server: ServerConfig{
			Addr:                "127.0.0.1:8080",
			MaxCalls:            0, // 0 = auto-derive max(4, NumCPU*2)
			MaxCallMinutes:      10,
			MaxSilenceTimeouts:  3,
			ReadHeaderTimeoutMs: 10000,
			PreStopDelayMs:      5000,
			ShutdownTimeoutMs:   30000,
			DrainTimeoutMs:      0, // 0 = align with MaxCallMinutes
			LogLevel:            "info",
			LogFormat:           "text",
		},
		WebRTC: WebRTCConfig{
			Port:                 8081,
			TURNCredentialTTLSec: 3600,
			DisconnectGraceMs:    12000,
			ConnectTimeoutMs:     15000,
		},
		Session: SessionConfig{
			SystemPrompt:            DefaultSystemPrompt,
			DefaultLanguage:         "en-US",
			MaxHistory:              24,
			PostPlaybackEchoGuardMs: 700,
			AgentHangupDrainMs:      1500,
			OtherHangupDrainMs:      150,
		},
		VAD: VADConfig{
			MinSpeechMs:    128,
			MinSilenceMs:   defaultMinSilenceMs,
			EnergyCenterDB: -28,
			EnergySlopeDB:  exp.VAD.EnergySlopeDB,
			PosThreshold:   exp.VAD.PosThreshold,
			NegThreshold:   exp.VAD.NegThreshold,
			HissZCR:        vad.DefaultHissZCR,
			HissLevelDB:    vad.DefaultHissLevelDB,
			HissFactor:     vad.DefaultHissFactor,
		},
		Endpoint: EndpointConfig{
			FixedSilenceMs:     750,
			TerminalSilenceMs:  450,
			HesitationMaxWords: 2,
			HesitationWords:    arbiter.DefaultHesitationWords(),
			TerminalPhrases:    arbiter.DefaultTerminalPhrases(),
			WMinMs:             200,
			WMaxMs:             1200,
			WMaxDigitMs:        exp.Endpoint.WMaxDigitMs,
			PHi:                0.85,
			PLo:                0.45,
			PPrefetch:          exp.Endpoint.PPrefetch,
		},
		BargeIn: BargeInConfig{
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
		ASR: asrCfg,
		LLM: LLMConfig{
			BaseURL: openai.DefaultBaseURL,
		},
		TTS: ttsCfg,
		Inference: InferenceConfig{
			TimeoutMs: 0, // 0 = auto-calibrate from worker /healthz warmup (fallback 500 ms)
		},
	}
}
