package config

import (
	"errors"
	"fmt"
	"io"
	"strings"

	"github.com/sayhi-captain/voxflow/internal/provider/asrreg"
	"github.com/sayhi-captain/voxflow/internal/provider/ttsreg"
)

// Validate checks required credentials, numeric bounds, and experiment/strategy
// invariants so misconfigurations fail fast at startup.
func (c Config) Validate() error {
	var missing []string
	asrSpec, ok := asrreg.Lookup(c.ASR.Provider)
	if !ok {
		return fmt.Errorf("asr.provider: unknown provider %q (want %s)", c.ASR.Provider, strings.Join(asrreg.Names(), "|"))
	}
	if c.ASR.APIKey == "" {
		missing = append(missing, asrSpec.EnvPrefix()+"_API_KEY")
	}
	if c.LLM.APIKey == "" {
		missing = append(missing, "OPENAI_API_KEY")
	}
	if c.LLM.Model == "" {
		missing = append(missing, "OPENAI_MODEL")
	}
	ttsSpec, ok := ttsreg.Lookup(c.TTS.Provider)
	if !ok {
		return fmt.Errorf("tts.provider: unknown provider %q (want %s)", c.TTS.Provider, strings.Join(ttsreg.Names(), "|"))
	}
	if c.TTS.APIKey == "" {
		missing = append(missing, strings.Join(ttsSpec.KeyEnvs, "|"))
	}
	if ttsSpec.RequiresVoice() && c.TTS.VoiceID == "" {
		missing = append(missing, ttsSpec.Prefix+"_VOICE_ID")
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
	if c.WebRTC.DisconnectGraceMs < 0 {
		errs = append(errs, errors.New("webrtc.disconnect_grace_ms must be >= 0"))
	}
	if c.WebRTC.ConnectTimeoutMs < 0 {
		errs = append(errs, errors.New("webrtc.connect_timeout_ms must be >= 0"))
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
	if c.TTS.MaxBufferDelayMs != nil && *c.TTS.MaxBufferDelayMs < 0 {
		errs = append(errs, errors.New("tts.max_buffer_delay_ms must be >= 0"))
	}
	if m, err := c.NewVADModel(); err != nil {
		errs = append(errs, err)
	} else if cl, ok := m.(io.Closer); ok {
		_ = cl.Close()
	}
	if _, err := c.NewEndpoint(); err != nil {
		errs = append(errs, err)
	}
	if _, err := c.BargeConfig().Normalize(); err != nil {
		errs = append(errs, err)
	}
	return errors.Join(errs...)
}
