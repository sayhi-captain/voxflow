// Command server runs live voice calls over WebSocket with Deepgram (ASR),
// OpenAI-compatible (LLM) and Cartesia (TTS).
//
// Configuration layers: built-in defaults -> optional JSON file (-config or
// VOXFLOW_CONFIG) -> environment variable overrides; see config.example.json
// and README.md.
package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"io/fs"
	"log/slog"
	"net"
	"net/http"
	"os"
	"os/signal"
	"strings"
	"syscall"
	"time"

	"github.com/sayhi-captain/voxflow/internal/clock"
	"github.com/sayhi-captain/voxflow/internal/config"
	"github.com/sayhi-captain/voxflow/internal/inference"
	"github.com/sayhi-captain/voxflow/internal/live"
	"github.com/sayhi-captain/voxflow/internal/pacer"
	"github.com/sayhi-captain/voxflow/internal/provider"
	"github.com/sayhi-captain/voxflow/internal/provider/cartesia"
	"github.com/sayhi-captain/voxflow/internal/provider/deepgram"
	"github.com/sayhi-captain/voxflow/internal/provider/openai"
	"github.com/sayhi-captain/voxflow/internal/rtc"
	"github.com/sayhi-captain/voxflow/internal/session"
	"github.com/sayhi-captain/voxflow/internal/telemetry"
	"github.com/sayhi-captain/voxflow/web"
)

func main() {
	if err := run(); err != nil {
		fmt.Fprintln(os.Stderr, "server:", err)
		os.Exit(1)
	}
}

func parseLogLevel(raw string) slog.Level {
	switch strings.ToLower(strings.TrimSpace(raw)) {
	case "debug":
		return slog.LevelDebug
	case "warn", "warning":
		return slog.LevelWarn
	case "error":
		return slog.LevelError
	default:
		return slog.LevelInfo
	}
}

func newLogger(levelStr, format string) *slog.Logger {
	var level slog.LevelVar
	level.Set(parseLogLevel(levelStr))
	opts := &slog.HandlerOptions{Level: &level}
	if strings.EqualFold(format, "json") {
		return slog.New(slog.NewJSONHandler(os.Stderr, opts))
	}
	return slog.New(slog.NewTextHandler(os.Stderr, opts))
}

func run() error {
	configPath := flag.String("config", "", "path to JSON config file (overrides VOXFLOW_CONFIG)")
	flag.Parse()

	cfg, err := config.Load(*configPath, os.Getenv)
	if err != nil {
		return err
	}
	exp := cfg.ExperimentConfig()
	log := newLogger(cfg.Server.LogLevel, cfg.Server.LogFormat)

	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()

	llm, tts, err := initProviders(ctx, cfg, log)
	if err != nil {
		return err
	}
	defer tts.Close()

	predictor, err := cfg.NewTurnPredictor()
	if err != nil {
		return err
	}
	if cli, ok := predictor.(*inference.Client); ok && cfg.Inference.TimeoutMs <= 0 {
		if timeout, h, hErr := cli.CalibrateTimeout(ctx); hErr == nil {
			log.LogAttrs(ctx, slog.LevelInfo, "infer_timeout_calibrated",
				slog.Int("cpu_cores", h.CPUCores),
				slog.Uint64("warmup_ms", uint64(h.WarmupMs)),
				slog.Int64("timeout_ms", timeout.Milliseconds()),
			)
		}
	}
	var backchannel provider.BackchannelClassifier
	if bc, ok := predictor.(provider.BackchannelClassifier); ok {
		backchannel = bc
	} else if strings.TrimSpace(cfg.Inference.SocketPath) != "" {
		if ic, icErr := cfg.NewInferenceClient(); icErr == nil {
			backchannel = ic
		}
	}

	pc := clock.NewReal()
	pw := pacer.New()
	go pw.Run(ctx, pc)

	caps := session.Capabilities{
		VAD:      cfg.VAD.Strategy,
		Endpoint: cfg.Endpoint.Strategy,
		BargeIn:  cfg.BargeIn.Strategy,
		Intent:   "direct_llm",
		ASR:      "deepgram/" + cfg.ASR.Model,
		LLM:      string(llm.Dialect()) + "/" + cfg.LLM.Model,
		TTS:      "cartesia/" + cfg.TTS.Model,
	}

	srv, err := live.New(live.Config{
		Experiment:              exp,
		System:                  cfg.Session.SystemPrompt,
		DefaultLanguage:         cfg.Session.DefaultLanguage,
		NewASRWithLang:          newASRFactory(cfg.ASR),
		LLM:                     llm,
		TTS:                     tts,
		NewVADModel:             cfg.NewVADModel,
		NewEndpoint:             cfg.NewEndpoint,
		Predictor:               predictor,
		Backchannel:             backchannel,
		BargeCfg:                cfg.BargeConfig(),
		Capabilities:            caps,
		ChunkerCfg:              cfg.ChunkerCfg(),
		EnablePrefetch:          cfg.Endpoint.EnablePrefetch,
		FillerDelayMs:           cfg.Session.FillerDelayMs,
		MaxHistory:              cfg.Session.MaxHistory,
		PostPlaybackEchoGuardMs: cfg.Session.PostPlaybackEchoGuardMs,
		AgentHangupDrain:        time.Duration(cfg.Session.AgentHangupDrainMs) * time.Millisecond,
		OtherHangupDrain:        time.Duration(cfg.Session.OtherHangupDrainMs) * time.Millisecond,
		Pacer:                   pw,
		PacerClock:              pc,
		MaxCalls:                cfg.Server.MaxCalls,
		MaxCall:                 time.Duration(cfg.Server.MaxCallMinutes) * time.Minute,
		MaxSilenceTimeouts:      cfg.Server.MaxSilenceTimeouts,
		Token:                   string(cfg.Server.Token),
		Log:                     log,
	})
	if err != nil {
		return err
	}

	rtcSrv, err := rtc.NewServer(srv, rtc.Config{
		Port:       cfg.WebRTC.Port,
		NAT1To1IP:  cfg.WebRTC.NAT1To1IP,
		ICEServers: cfg.WebRTC.ICEServers,
		Log:        log,
	})
	if err != nil {
		return err
	}
	defer rtcSrv.Close()

	return serveHTTP(ctx, cfg, srv, rtcSrv, log, caps, llm.Dialect())
}

func initProviders(ctx context.Context, cfg config.Config, log *slog.Logger) (*openai.LLM, *cartesia.TTS, error) {
	llm, err := openai.New(openai.Config{
		APIKey:           string(cfg.LLM.APIKey),
		Model:            cfg.LLM.Model,
		BaseURL:          cfg.LLM.BaseURL,
		Provider:         cfg.LLM.Provider,
		ExtraBody:        cfg.LLM.ExtraBody,
		EnableThinking:   cfg.LLM.EnableThinking,
		AllowCompression: cfg.LLM.AllowCompression,
		OnTiming: func(t openai.Timing) {
			logLLMTiming(ctx, log, t)
		},
	})
	if err != nil {
		return nil, nil, err
	}
	tts, err := cartesia.New(cartesia.Config{
		APIKey:           string(cfg.TTS.APIKey),
		VoiceID:          cfg.TTS.VoiceID,
		Model:            cfg.TTS.Model,
		Version:          cfg.TTS.Version,
		URL:              cfg.TTS.URL,
		MaxBufferDelayMs: cfg.TTS.MaxBufferDelayMs,
	})
	if err != nil {
		return nil, nil, err
	}
	return llm, tts, nil
}

func newASRFactory(asrCfg config.ASRConfig) func(context.Context, string) (live.ASR, error) {
	return func(ctx context.Context, lang string) (live.ASR, error) {
		return deepgram.Dial(ctx, deepgram.Config{
			APIKey:   string(asrCfg.APIKey),
			Model:    asrCfg.Model,
			Language: lang,
			URL:      asrCfg.URL,
		})
	}
}

func logLLMTiming(ctx context.Context, log *slog.Logger, t openai.Timing) {
	lvl := slog.LevelInfo
	errStr := ""
	if t.Err != nil {
		errStr = t.Err.Error()
		if errors.Is(t.Err, context.Canceled) || errors.Is(t.Err, context.DeadlineExceeded) {
			lvl = slog.LevelWarn
		} else {
			lvl = slog.LevelError
		}
	}
	attrs := []slog.Attr{
		slog.Int64("call_id", int64(t.Tags.Session)),
		slog.Uint64("turn", t.Tags.TurnID),
		slog.Uint64("gen", t.Tags.GenID),
		slog.String("dialect", string(t.Dialect)),
		slog.String("model", t.Model),
		slog.String("thinking_param", t.ThinkingParam),
		slog.Bool("reused_conn", t.ReusedConn),
		slog.Int64("connect_ms", t.Connect.Milliseconds()),
		slog.Int64("headers_ms", t.Headers.Milliseconds()),
		slog.Bool("reasoning_seen", t.ReasoningSeen),
		slog.Int64("reasoning_ms", t.ReasoningTime.Milliseconds()),
		slog.Int64("first_token_ms", t.FirstToken.Milliseconds()),
		slog.Int64("total_ms", t.Total.Milliseconds()),
		slog.Int("status", t.Status),
		slog.Bool("ok", t.CompletedOK),
	}
	if t.CancelStage != "" {
		attrs = append(attrs, slog.String("cancel_stage", t.CancelStage))
	}
	if errStr != "" {
		attrs = append(attrs, slog.String("err", errStr))
	}
	log.LogAttrs(ctx, lvl, "llm_timing", attrs...)
}

func serveHTTP(ctx context.Context, cfg config.Config, srv *live.Server, rtcSrv *rtc.Server, log *slog.Logger, caps session.Capabilities, dialect openai.Dialect) error {
	static, err := fs.Sub(web.FS, ".")
	if err != nil {
		return err
	}
	prom := telemetry.NewPromRegistry()
	mux := http.NewServeMux()
	mux.Handle("/", http.FileServer(http.FS(static)))
	mux.HandleFunc("/ws", srv.ServeWS)
	mux.HandleFunc("/rtc/offer", rtcSrv.ServeOffer)
	mux.Handle("/metrics", prom.Handler())
	mux.HandleFunc("/healthz", func(w http.ResponseWriter, _ *http.Request) { fmt.Fprintln(w, "ok") })

	host, _, _ := net.SplitHostPort(cfg.Server.Addr)
	if ip := net.ParseIP(host); host != "localhost" && (ip == nil || !ip.IsLoopback()) && cfg.Server.Token == "" {
		log.LogAttrs(ctx, slog.LevelWarn, "insecure_listen_addr",
			slog.String("addr", cfg.Server.Addr),
			slog.String("detail", "listening on non-loopback without VOXFLOW_TOKEN"),
		)
	}

	hs := &http.Server{
		Addr:              cfg.Server.Addr,
		Handler:           mux,
		ReadHeaderTimeout: cfg.ReadHeaderTimeout(),
	}
	errc := make(chan error, 1)
	go func() { errc <- hs.ListenAndServe() }()
	logListening(ctx, log, cfg, rtcSrv, caps, dialect)

	select {
	case err := <-errc:
		if !errors.Is(err, http.ErrServerClosed) {
			return err
		}
	case <-ctx.Done():
		sctx, c := context.WithTimeout(context.Background(), cfg.ShutdownTimeout())
		defer c()
		_ = hs.Shutdown(sctx)
	}
	return nil
}

func logListening(ctx context.Context, log *slog.Logger, cfg config.Config, rtcSrv *rtc.Server, caps session.Capabilities, dialect openai.Dialect) {
	log.LogAttrs(ctx, slog.LevelInfo, "voxflow_listening",
		slog.String("addr", cfg.Server.Addr),
		slog.Int("webrtc_port", cfg.WebRTC.Port),
		slog.String("webrtc_codec", rtcSrv.CodecMimeType()),
		slog.String("vad_strategy", caps.VAD),
		slog.String("endpoint_strategy", caps.Endpoint),
		slog.String("barge_in_strategy", caps.BargeIn),
		slog.String("intent_strategy", caps.Intent),
		slog.String("asr_cap", caps.ASR),
		slog.String("llm_cap", caps.LLM),
		slog.String("tts_cap", caps.TTS),
		slog.Int("fixed_silence_ms", cfg.Endpoint.FixedSilenceMs),
		slog.Int("min_speech_ms", cfg.VAD.MinSpeechMs),
		slog.Int("vad_min_silence_ms", cfg.VAD.MinSilenceMs),
		slog.Float64("vad_center_db", cfg.VAD.EnergyCenterDB),
		slog.String("llm_dialect", string(dialect)),
		slog.String("llm_model", cfg.LLM.Model),
		slog.String("asr_model", cfg.ASR.Model),
		slog.String("tts_model", cfg.TTS.Model),
		slog.String("infer_socket", cfg.Inference.SocketPath),
		slog.String("config_hash", cfg.ExperimentConfig().Hash()),
		slog.Int("max_calls", cfg.Server.MaxCalls),
	)
}
