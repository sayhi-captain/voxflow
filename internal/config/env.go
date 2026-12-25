package config

import (
	"encoding/json"
	"fmt"
	"math"
	"strconv"
	"strings"
)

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
	sec("OPENAI_API_KEY", &cfg.LLM.APIKey)
	sec("VOXFLOW_TOKEN", &cfg.Server.Token)

	if err := applyASREnv(cfg, getenv, str); err != nil {
		return err
	}
	str("VOXFLOW_LANGUAGE", &cfg.ASR.Language)
	str("VOXFLOW_LANGUAGE", &cfg.Session.DefaultLanguage)

	str("OPENAI_MODEL", &cfg.LLM.Model)
	str("OPENAI_BASE_URL", &cfg.LLM.BaseURL)
	str("OPENAI_PROVIDER", &cfg.LLM.Provider)
	str("VOXFLOW_LLM_FALLBACK_PROVIDER", &cfg.LLM.FallbackProvider)
	str("VOXFLOW_LLM_FALLBACK_MODEL", &cfg.LLM.FallbackModel)
	str("VOXFLOW_LLM_FALLBACK_BASE_URL", &cfg.LLM.FallbackBaseURL)
	sec("VOXFLOW_LLM_FALLBACK_API_KEY", &cfg.LLM.FallbackAPIKey)
	flag("OPENAI_ENABLE_THINKING", &cfg.LLM.EnableThinking)
	flag("OPENAI_ALLOW_COMPRESSION", &cfg.LLM.AllowCompression)
	if raw := strings.TrimSpace(getenv("OPENAI_EXTRA_BODY")); raw != "" {
		var m map[string]any
		if err := json.Unmarshal([]byte(raw), &m); err != nil {
			return fmt.Errorf("OPENAI_EXTRA_BODY: %w", err)
		}
		cfg.LLM.ExtraBody = m
	}

	if err := applyTTSEnv(cfg, getenv, str, num); err != nil {
		return err
	}
	flag("VOXFLOW_ENABLE_PREFETCH", &cfg.Endpoint.EnablePrefetch)

	// Server & session
	str("VOXFLOW_ADDR", &cfg.Server.Addr)
	str("VOXFLOW_LOG_LEVEL", &cfg.Server.LogLevel)
	str("VOXFLOW_LOG_FORMAT", &cfg.Server.LogFormat)
	if rawR := strings.TrimSpace(getenv("VOXFLOW_RESPONSIVENESS")); rawR != "" {
		r, err := strconv.ParseFloat(rawR, 64)
		if err != nil || math.IsNaN(r) || r < 0 || r > 1 {
			return fmt.Errorf("VOXFLOW_RESPONSIVENESS: must be a float in [0.0, 1.0], got %q", rawR)
		}
		cfg.Session.Responsiveness = &r
		applyResponsiveness(cfg, r)
	} else if cfg.Session.Responsiveness != nil {
		r := *cfg.Session.Responsiveness
		if math.IsNaN(r) || r < 0 || r > 1 {
			return fmt.Errorf("session.responsiveness: must be in [0.0, 1.0], got %v", r)
		}
		applyResponsiveness(cfg, r)
	}
	str("VOXFLOW_FILLER_DIR", &cfg.Session.FillerDir)
	str("VOXFLOW_SYSTEM_PROMPT", &cfg.Session.SystemPrompt)
	str("VOXFLOW_SILERO_MODEL_PATH", &cfg.VAD.SileroModelPath)
	str("VOXFLOW_INFER_SOCKET", &cfg.Inference.SocketPath)
	str("VOXFLOW_INFER_BC_SOCKET", &cfg.Inference.BCAddress)
	str("VOXFLOW_WEBRTC_NAT_1TO1_IP", &cfg.WebRTC.NAT1To1IP)
	str("VOXFLOW_WEBRTC_TURN_USERNAME", &cfg.WebRTC.TURNUsername)
	sec("VOXFLOW_WEBRTC_TURN_CREDENTIAL", &cfg.WebRTC.TURNCredential)
	sec("VOXFLOW_WEBRTC_TURN_SHARED_SECRET", &cfg.WebRTC.TURNSharedSecret)
	if raw := strings.TrimSpace(getenv("VOXFLOW_WEBRTC_ICE_SERVERS")); raw != "" {
		var list []string
		for _, item := range strings.Split(raw, ",") {
			if s := strings.TrimSpace(item); s != "" {
				list = append(list, s)
			}
		}
		cfg.WebRTC.ICEServers = list
	}
	rawEscape := strings.TrimSpace(getenv("VOXFLOW_BARGE_ESCAPE_PHRASES"))
	if rawEscape == "" {
		rawEscape = strings.TrimSpace(getenv("INFER_ESCAPE_PHRASES"))
	}
	if rawEscape != "" {
		if strings.EqualFold(rawEscape, "none") || strings.EqualFold(rawEscape, "off") {
			cfg.BargeIn.EscapePhrases = nil
		} else {
			var list []string
			for _, item := range strings.Split(rawEscape, ",") {
				if s := strings.TrimSpace(item); s != "" {
					list = append(list, s)
				}
			}
			cfg.BargeIn.EscapePhrases = list
		}
	}

	for _, fn := range []func() error{
		func() error { return num("VOXFLOW_WEBRTC_PORT", &cfg.WebRTC.Port) },
		func() error { return num("VOXFLOW_WEBRTC_TURN_TTL_SEC", &cfg.WebRTC.TURNCredentialTTLSec) },
		func() error { return num("VOXFLOW_WEBRTC_DISCONNECT_GRACE_MS", &cfg.WebRTC.DisconnectGraceMs) },
		func() error { return num("VOXFLOW_WEBRTC_CONNECT_TIMEOUT_MS", &cfg.WebRTC.ConnectTimeoutMs) },
		func() error { return num("VOXFLOW_MAX_CALLS", &cfg.Server.MaxCalls) },
		func() error { return num("VOXFLOW_MAX_CALL_MINUTES", &cfg.Server.MaxCallMinutes) },
		func() error { return num("VOXFLOW_PRESTOP_DELAY_MS", &cfg.Server.PreStopDelayMs) },
		func() error { return num("VOXFLOW_SHUTDOWN_TIMEOUT_MS", &cfg.Server.ShutdownTimeoutMs) },
		func() error { return num("VOXFLOW_DRAIN_TIMEOUT_MS", &cfg.Server.DrainTimeoutMs) },
		func() error { return num("VOXFLOW_MAX_SILENCE_TIMEOUTS", &cfg.Server.MaxSilenceTimeouts) },
		func() error { return num("VOXFLOW_FIXED_SILENCE_MS", &cfg.Endpoint.FixedSilenceMs) },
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
		func() error { return num("VOXFLOW_INFER_MAX_IDLE_CONNS", &cfg.Inference.MaxIdleConns) },
		func() error { return num("VOXFLOW_W_MIN_MS", &cfg.Endpoint.WMinMs) },
		func() error { return num("VOXFLOW_W_MAX_MS", &cfg.Endpoint.WMaxMs) },
		func() error { return num("VOXFLOW_W_MAX_DIGIT_MS", &cfg.Endpoint.WMaxDigitMs) },
		func() error { return flt("VOXFLOW_P_HI", &cfg.Endpoint.PHi) },
		func() error { return flt("VOXFLOW_P_LO", &cfg.Endpoint.PLo) },
		func() error { return flt("VOXFLOW_P_PREFETCH", &cfg.Endpoint.PPrefetch) },
		func() error { return num("VOXFLOW_FILLER_DELAY_MS", &cfg.Session.FillerDelayMs) },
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
	return nil
}
