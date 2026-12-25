package config

import (
	"strings"
	"time"

	"github.com/sayhi-captain/voxflow/internal/arbiter"
	"github.com/sayhi-captain/voxflow/internal/chunker"
	"github.com/sayhi-captain/voxflow/internal/clock"
	"github.com/sayhi-captain/voxflow/internal/experiment"
	"github.com/sayhi-captain/voxflow/internal/inference"
	"github.com/sayhi-captain/voxflow/internal/provider"
	"github.com/sayhi-captain/voxflow/internal/vad"
)

// defaultHesitationSilenceMs applies only when a caller explicitly supplies
// custom lexical hesitation words in JSON config.
const defaultHesitationSilenceMs = 1200

// BargeConfig converts BargeInConfig to arbiter.BargeConfig.
// Live calls always run two-stage full-duplex barge-in arbitration.
func (c Config) BargeConfig() arbiter.BargeConfig {
	return arbiter.BargeConfig{
		Strategy:               arbiter.BargeTwoStage,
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
		EscapeMatcher:          arbiter.NewEscapePhraseMatcher(c.BargeIn.EscapePhrases),
	}
}

// ExperimentConfig builds the validated experiment.Config snapshot used by the
// call kernel and config hash.
func (c Config) ExperimentConfig() experiment.Config {
	exp := experiment.Default()
	exp.Endpoint.Arm = c.EndpointStrategy()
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
	exp.Barge.Strategy = arbiter.BargeTwoStage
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
	exp.VAD.PosThreshold = c.VAD.PosThreshold
	exp.VAD.NegThreshold = c.VAD.NegThreshold
	exp.Providers.MockRouteMs = 0
	return exp
}

// NewVADModel instantiates the auto-detected VAD Model.
func (c Config) NewVADModel() (vad.Model, error) {
	return vad.NewModelWithSilero(c.VADStrategy(), vad.EnergyConfig{
		CenterDB:    c.VAD.EnergyCenterDB,
		SlopeDB:     c.VAD.EnergySlopeDB,
		HissZCR:     c.VAD.HissZCR,
		HissLevelDB: c.VAD.HissLevelDB,
		HissFactor:  c.VAD.HissFactor,
	}, vad.SileroConfig{
		ModelPath: c.VAD.SileroModelPath,
	})
}

// NewEndpoint instantiates the auto-detected Endpoint policy.
func (c Config) NewEndpoint() (arbiter.Endpoint, error) {
	return arbiter.NewEndpoint(arbiter.EndpointConfig{
		Strategy:          c.EndpointStrategy(),
		BaseSamples:       clock.MsToSamples(int64(c.Endpoint.FixedSilenceMs)),
		HesitationSamples: clock.MsToSamples(defaultHesitationSilenceMs),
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

// PreStopDelay returns the delay between StartDrain (which makes /healthz
// return 503) and closing the HTTP listener so load balancers can de-register
// the instance before connections stop being accepted.
func (c Config) PreStopDelay() time.Duration {
	if c.Server.PreStopDelayMs <= 0 {
		return 0
	}
	return time.Duration(c.Server.PreStopDelayMs) * time.Millisecond
}

// ShutdownTimeout returns the HTTP server graceful Shutdown timeout.
func (c Config) ShutdownTimeout() time.Duration {
	if c.Server.ShutdownTimeoutMs <= 0 {
		return 5 * time.Second
	}
	return time.Duration(c.Server.ShutdownTimeoutMs) * time.Millisecond
}

// DrainTimeout returns the budget for waiting on active voice calls to finish
// before cancelling them. When DrainTimeoutMs is unset (0), it aligns with
// MaxCallMinutes (default 10m) so active long calls are not prematurely cut.
func (c Config) DrainTimeout() time.Duration {
	if c.Server.DrainTimeoutMs > 0 {
		return time.Duration(c.Server.DrainTimeoutMs) * time.Millisecond
	}
	if c.Server.MaxCallMinutes > 0 {
		return time.Duration(c.Server.MaxCallMinutes) * time.Minute
	}
	return 10 * time.Minute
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
		BCAddress:    strings.TrimSpace(c.Inference.BCAddress),
		Timeout:      timeout,
		MaxIdleConns: c.Inference.MaxIdleConns,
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
