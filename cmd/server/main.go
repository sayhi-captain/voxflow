// Command server runs live voice calls over WebSocket and WebRTC using
// auto-detected ASR/TTS providers (via asrreg/ttsreg) and an OpenAI-compatible LLM.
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
	"strconv"
	"strings"
	"sync"
	"syscall"
	"time"

	"github.com/sayhi-captain/voxflow/internal/arbiter"
	"github.com/sayhi-captain/voxflow/internal/clock"
	"github.com/sayhi-captain/voxflow/internal/config"
	"github.com/sayhi-captain/voxflow/internal/inference"
	"github.com/sayhi-captain/voxflow/internal/live"
	"github.com/sayhi-captain/voxflow/internal/pacer"
	"github.com/sayhi-captain/voxflow/internal/provider"
	"github.com/sayhi-captain/voxflow/internal/provider/asrreg"
	"github.com/sayhi-captain/voxflow/internal/provider/openai"
	"github.com/sayhi-captain/voxflow/internal/provider/ttsreg"
	"github.com/sayhi-captain/voxflow/internal/rtc"
	"github.com/sayhi-captain/voxflow/internal/session"
	"github.com/sayhi-captain/voxflow/internal/telemetry"
	"github.com/sayhi-captain/voxflow/web"
)

func main() {
	if err := run(); err != nil {
		_, _ = fmt.Fprintln(os.Stderr, "server:", err)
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

	llm, llmDialect, tts, err := initProviders(ctx, cfg, log)
	if err != nil {
		return err
	}
	defer func() { _ = tts.Close() }()

	// Pre-warm upstream provider pools at startup and probe availability so
	// unhealthy primaries fail over before the first call arrives.
	warmProvidersAtStartup(ctx, llm, tts, parseWarmLanguages(cfg.Session.DefaultLanguage), log)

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

	asrDialer := newASRFallbackDialer(cfg.ASR, log)
	asrCap := asrDialer.ActiveCap()
	if asrCap == "" {
		asrCap = cfg.ASR.Provider + "/" + cfg.ASR.Model
	}
	llmCap := llm.ActiveCap()
	if llmCap == "" {
		llmCap = string(llmDialect) + "/" + cfg.LLM.Model
	}
	ttsCap := cfg.TTS.Provider + "/" + cfg.TTS.Model
	if ac, ok := tts.(interface{ ActiveCap() string }); ok {
		if liveCap := ac.ActiveCap(); liveCap != "" {
			ttsCap = liveCap
		}
	}
	caps := session.Capabilities{
		VAD:      cfg.VADStrategy(),
		Endpoint: cfg.EndpointStrategy(),
		BargeIn:  arbiter.BargeTwoStage,
		Intent:   "direct_llm",
		ASR:      asrCap,
		LLM:      llmCap,
		TTS:      ttsCap,
	}

	var fillers *session.FillerManager
	if dir := strings.TrimSpace(cfg.Session.FillerDir); dir != "" {
		fm, fErr := session.LoadFillerDir(dir)
		if fErr != nil {
			return fmt.Errorf("load filler dir %q: %w", dir, fErr)
		}
		fillers = fm
		log.LogAttrs(ctx, slog.LevelInfo, "fillers_loaded",
			slog.String("dir", dir),
			slog.Int("clips", fm.Len()),
		)
	}

	prom := telemetry.NewPromRegistry()

	var fallbackASRFn func(context.Context, string) (live.ASR, error)
	if asrDialer.HasFallback() {
		fallbackASRFn = func(ctx context.Context, lang string) (live.ASR, error) {
			return asrDialer.DialFallback(ctx, lang)
		}
	}

	srv, err := live.New(live.Config{
		Experiment:      exp,
		System:          cfg.Session.SystemPrompt,
		DefaultLanguage: cfg.Session.DefaultLanguage,
		NewASRWithLang: func(ctx context.Context, lang string) (live.ASR, error) {
			return asrDialer.Dial(ctx, lang)
		},
		NewFallbackASRWithLang:  fallbackASRFn,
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
		Fillers:                 fillers,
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
		Prom:                    prom,
		Log:                     log,
	})
	if err != nil {
		return err
	}

	rtcSrv, err := rtc.NewServer(srv, rtc.Config{
		Port:              cfg.WebRTC.Port,
		NAT1To1IP:         cfg.WebRTC.NAT1To1IP,
		ICEServers:        cfg.WebRTC.ICEServers,
		TURNUsername:      cfg.WebRTC.TURNUsername,
		TURNCredential:    string(cfg.WebRTC.TURNCredential),
		TURNSharedSecret:  string(cfg.WebRTC.TURNSharedSecret),
		TURNCredentialTTL: time.Duration(cfg.WebRTC.TURNCredentialTTLSec) * time.Second,
		DisconnectGrace:   time.Duration(cfg.WebRTC.DisconnectGraceMs) * time.Millisecond,
		ConnectTimeout:    time.Duration(cfg.WebRTC.ConnectTimeoutMs) * time.Millisecond,
		Log:               log,
	})
	if err != nil {
		return err
	}
	defer rtcSrv.Close()

	return serveHTTP(ctx, cfg, srv, rtcSrv, prom, log, caps, llmDialect)
}

func initProviders(ctx context.Context, cfg config.Config, log *slog.Logger) (*provider.FallbackLLM, openai.Dialect, ttsreg.Synth, error) {
	primaryLLM, err := openai.New(openai.Config{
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
		return nil, "", nil, err
	}
	var (
		fbLLM     provider.LLM
		fbLLMName string
		fbLLMCap  string
	)
	if fbModel := strings.TrimSpace(cfg.LLM.FallbackModel); fbModel != "" {
		fbKey := string(cfg.LLM.FallbackAPIKey)
		if fbKey == "" {
			fbKey = string(cfg.LLM.APIKey)
		}
		fbBase := strings.TrimSpace(cfg.LLM.FallbackBaseURL)
		if fbBase == "" {
			fbBase = cfg.LLM.BaseURL
		}
		fbProv := strings.TrimSpace(cfg.LLM.FallbackProvider)
		if fbProv == "" {
			fbProv = cfg.LLM.Provider
		}
		if secondary, fbErr := openai.New(openai.Config{
			APIKey:           fbKey,
			Model:            fbModel,
			BaseURL:          fbBase,
			Provider:         fbProv,
			EnableThinking:   cfg.LLM.EnableThinking,
			AllowCompression: cfg.LLM.AllowCompression,
			OnTiming: func(t openai.Timing) {
				logLLMTiming(ctx, log, t)
			},
		}); fbErr != nil {
			log.LogAttrs(ctx, slog.LevelWarn, "llm_fallback_init_failed",
				slog.String("model", fbModel), slog.String("err", fbErr.Error()))
		} else {
			fbLLM = secondary
			fbLLMName = string(secondary.Dialect())
			fbLLMCap = secondary.ActiveCap()
		}
	}
	llm := provider.NewFallbackLLM(string(primaryLLM.Dialect()), primaryLLM, fbLLMName, fbLLM, log).
		WithCaps(primaryLLM.ActiveCap(), fbLLMCap)

	spec, ok := ttsreg.Lookup(cfg.TTS.Provider)
	if !ok {
		return nil, "", nil, fmt.Errorf("unknown TTS provider %q", cfg.TTS.Provider)
	}
	tts, err := spec.New(ttsreg.Params{
		APIKey:           string(cfg.TTS.APIKey),
		VoiceID:          cfg.TTS.VoiceID,
		Model:            cfg.TTS.Model,
		Version:          cfg.TTS.Version,
		URL:              cfg.TTS.URL,
		MaxBufferDelayMs: cfg.TTS.MaxBufferDelayMs,
		Log:              log,
	})
	if err != nil {
		return nil, "", nil, err
	}
	if fbName := strings.TrimSpace(cfg.TTS.FallbackProvider); fbName != "" && cfg.TTS.FallbackAPIKey != "" {
		if fbSpec, fbOK := ttsreg.Lookup(fbName); fbOK {
			fbTTS, fbErr := fbSpec.New(ttsreg.Params{
				APIKey:  string(cfg.TTS.FallbackAPIKey),
				VoiceID: cfg.TTS.FallbackVoiceID,
				Model:   cfg.TTS.FallbackModel,
				URL:     cfg.TTS.FallbackURL,
				Log:     log,
			})
			if fbErr != nil {
				log.LogAttrs(ctx, slog.LevelWarn, "tts_fallback_init_failed",
					slog.String("provider", fbName), slog.String("err", fbErr.Error()))
			} else {
				tts = ttsreg.NewFallback(cfg.TTS.Provider, tts, fbName, fbTTS, log).
					WithCaps(cfg.TTS.Provider+"/"+cfg.TTS.Model, fbName+"/"+cfg.TTS.FallbackModel)
			}
		}
	}
	return llm, primaryLLM.Dialect(), tts, nil
}

func parseWarmLanguages(spec string) []string {
	parts := strings.Split(spec, ",")
	out := make([]string, 0, len(parts))
	for _, p := range parts {
		l := strings.ToLower(strings.TrimSpace(p))
		if l == "" || l == "multi" || l == "auto" {
			continue
		}
		out = append(out, l)
	}
	return out
}

func warmProvidersAtStartup(ctx context.Context, llm *provider.FallbackLLM, tts ttsreg.Synth, langs []string, log *slog.Logger) {
	wctx, cancel := context.WithTimeout(ctx, 8*time.Second)
	defer cancel()

	start := time.Now()
	var (
		wg     sync.WaitGroup
		llmErr error
		ttsErr error
	)
	wg.Add(2)
	go func() {
		defer wg.Done()
		llmErr = llm.Warm(wctx)
	}()
	go func() {
		defer wg.Done()
		if len(langs) > 0 {
			if wl, ok := tts.(interface {
				WarmLanguages(context.Context, []string) error
			}); ok {
				ttsErr = wl.WarmLanguages(wctx, langs)
				return
			}
		}
		if w, ok := tts.(interface{ Warm(context.Context) error }); ok {
			ttsErr = w.Warm(wctx)
		}
	}()
	wg.Wait()

	attrs := []slog.Attr{
		slog.Bool("llm_ok", llmErr == nil),
		slog.Bool("tts_ok", ttsErr == nil),
		slog.Int64("elapsed_ms", time.Since(start).Milliseconds()),
	}
	if ac := llm.ActiveCap(); ac != "" {
		attrs = append(attrs, slog.String("active_llm_cap", ac))
	}
	if ac, ok := tts.(interface{ ActiveCap() string }); ok {
		attrs = append(attrs, slog.String("active_tts_cap", ac.ActiveCap()))
	}
	if llmErr != nil {
		attrs = append(attrs, slog.String("llm_err", llmErr.Error()))
	}
	if ttsErr != nil {
		attrs = append(attrs, slog.String("tts_err", ttsErr.Error()))
	}
	lvl := slog.LevelInfo
	if llmErr != nil || ttsErr != nil {
		lvl = slog.LevelWarn
	}
	log.LogAttrs(ctx, lvl, "providers_warmed", attrs...)
}

func newASRFallbackDialer(asrCfg config.ASRConfig, log *slog.Logger) *asrreg.FallbackDialer {
	primarySpec, primaryOK := asrreg.Lookup(asrCfg.Provider)
	primaryFn := func(ctx context.Context, lang string) (asrreg.Stream, error) {
		if !primaryOK {
			return nil, fmt.Errorf("unknown ASR provider %q", asrCfg.Provider)
		}
		return primarySpec.Dial(ctx, asrreg.Params{APIKey: string(asrCfg.APIKey), Model: asrCfg.Model, Language: lang, URL: asrCfg.URL})
	}
	var (
		fbFn   asrreg.DialFunc
		fbName string
		fbCap  string
	)
	if prov := strings.TrimSpace(asrCfg.FallbackProvider); prov != "" {
		if fbSpec, fbOK := asrreg.Lookup(prov); fbOK {
			apiKey := string(asrCfg.FallbackAPIKey)
			if apiKey == "" {
				apiKey = strings.TrimSpace(os.Getenv(fbSpec.EnvPrefix() + "_API_KEY"))
			}
			if apiKey != "" {
				model := strings.TrimSpace(asrCfg.FallbackModel)
				if model == "" {
					model = fbSpec.DefaultModel
				}
				u := strings.TrimSpace(asrCfg.FallbackURL)
				if u == "" {
					u = fbSpec.DefaultURL
				}
				fbName = fbSpec.Name
				fbCap = fbSpec.Name + "/" + model
				fbFn = func(ctx context.Context, lang string) (asrreg.Stream, error) {
					return fbSpec.Dial(ctx, asrreg.Params{APIKey: apiKey, Model: model, Language: lang, URL: u})
				}
			}
		}
	}
	return asrreg.NewFallbackDialer(asrCfg.Provider, primaryFn, fbName, fbFn, log).
		WithCaps(asrCfg.Provider+"/"+asrCfg.Model, fbCap)
}

func logLLMTiming(ctx context.Context, log *slog.Logger, t openai.Timing) {
	lvl := slog.LevelInfo
	errStr := ""
	isSpeculative := t.Tags.GenID == 0
	if t.Err != nil {
		errStr = t.Err.Error()
		if isSpeculative && errors.Is(t.Err, context.Canceled) {
			lvl = slog.LevelDebug
		} else if errors.Is(t.Err, context.Canceled) || errors.Is(t.Err, context.DeadlineExceeded) {
			lvl = slog.LevelWarn
		} else {
			lvl = slog.LevelError
		}
	}
	callID := t.Tags.CallUUID
	if callID == "" {
		callID = strconv.FormatUint(uint64(t.Tags.Session), 10)
	}
	attrs := []slog.Attr{
		slog.String("call_id", callID),
		slog.Uint64("turn", t.Tags.TurnID),
		slog.Uint64("gen", t.Tags.GenID),
	}
	if isSpeculative {
		attrs = append(attrs, slog.Bool("speculative", true))
	}
	attrs = append(attrs,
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
	)
	if t.CancelStage != "" {
		attrs = append(attrs, slog.String("cancel_stage", t.CancelStage))
	}
	if errStr != "" {
		attrs = append(attrs, slog.String("err", errStr))
	}
	log.LogAttrs(ctx, lvl, "llm_timing", attrs...)
}

func serveHTTP(ctx context.Context, cfg config.Config, srv *live.Server, rtcSrv *rtc.Server, prom *telemetry.PromRegistry, log *slog.Logger, caps session.Capabilities, dialect openai.Dialect) error {
	static, err := fs.Sub(web.FS, ".")
	if err != nil {
		return err
	}
	mux := http.NewServeMux()
	mux.Handle("/", http.FileServer(http.FS(static)))
	mux.HandleFunc("/ws", srv.ServeWS)
	mux.HandleFunc("/rtc/ice", rtcSrv.ServeICE)
	mux.HandleFunc("/rtc/offer", rtcSrv.ServeOffer)
	mux.HandleFunc("/rtc/restart", rtcSrv.ServeRestart)
	metricsHandler := prom.Handler()
	mux.HandleFunc("/metrics", func(w http.ResponseWriter, r *http.Request) {
		if !srv.AuthorizeRequest(r) {
			http.Error(w, "unauthorized", http.StatusUnauthorized)
			return
		}
		metricsHandler.ServeHTTP(w, r)
	})
	mux.HandleFunc("/healthz", func(w http.ResponseWriter, _ *http.Request) {
		if srv.IsDraining() {
			http.Error(w, "draining", http.StatusServiceUnavailable)
			return
		}
		_, _ = fmt.Fprintln(w, "ok")
	})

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
		srv.StartDrain()
		drainBase := context.WithoutCancel(ctx)
		preStop := cfg.PreStopDelay()
		shutdownTimeout := cfg.ShutdownTimeout()
		drainTimeout := cfg.DrainTimeout()
		log.LogAttrs(drainBase, slog.LevelInfo, "server_draining",
			slog.Int64("pre_stop_delay_ms", preStop.Milliseconds()),
			slog.Int64("http_shutdown_timeout_ms", shutdownTimeout.Milliseconds()),
			slog.Int64("drain_timeout_ms", drainTimeout.Milliseconds()),
		)
		if preStop > 0 {
			// Keep the HTTP listener open briefly after StartDrain so load
			// balancers observe /healthz returning 503 before de-registration.
			time.Sleep(preStop)
		}
		httpCtx, httpCancel := context.WithTimeout(drainBase, shutdownTimeout)
		_ = hs.Shutdown(httpCtx)
		httpCancel()

		drainCtx, drainCancel := context.WithTimeout(drainBase, drainTimeout)
		drainErr := srv.Drain(drainCtx)
		drainCancel()
		log.LogAttrs(drainBase, slog.LevelInfo, "server_drained",
			slog.Bool("timed_out", drainErr != nil),
		)
	}
	return nil
}

func logListening(ctx context.Context, log *slog.Logger, cfg config.Config, rtcSrv *rtc.Server, caps session.Capabilities, dialect openai.Dialect) {
	activeTTSModel := cfg.TTS.Model
	if _, m, ok := strings.Cut(caps.TTS, "/"); ok && m != "" {
		activeTTSModel = m
	}
	attrs := []slog.Attr{
		slog.String("addr", cfg.Server.Addr),
		slog.Int("webrtc_port", cfg.WebRTC.Port),
		slog.String("webrtc_codec", rtcSrv.CodecMimeType()),
		slog.String("language", cfg.Session.DefaultLanguage),
		slog.String("asr_provider", cfg.ASR.Provider),
		slog.String("asr_fallback_provider", cfg.ASR.FallbackProvider),
		slog.String("tts_provider", cfg.TTS.Provider),
		slog.String("tts_fallback_provider", cfg.TTS.FallbackProvider),
		slog.String("llm_fallback_model", cfg.LLM.FallbackModel),
		slog.String("vad_strategy", caps.VAD),
		slog.String("endpoint_strategy", caps.Endpoint),
		slog.String("barge_in_strategy", caps.BargeIn),
		slog.String("intent_strategy", caps.Intent),
		slog.String("asr_cap", caps.ASR),
		slog.String("llm_cap", caps.LLM),
		slog.String("tts_cap", caps.TTS),
		slog.Bool("prefetch", cfg.Endpoint.EnablePrefetch),
		slog.String("filler_dir", cfg.Session.FillerDir),
		slog.Int("fixed_silence_ms", cfg.Endpoint.FixedSilenceMs),
		slog.Int("min_speech_ms", cfg.VAD.MinSpeechMs),
		slog.Int("vad_min_silence_ms", cfg.VAD.MinSilenceMs),
		slog.Float64("vad_center_db", cfg.VAD.EnergyCenterDB),
		slog.String("llm_dialect", string(dialect)),
		slog.String("llm_model", cfg.LLM.Model),
		slog.String("asr_model", cfg.ASR.Model),
		slog.String("tts_model", activeTTSModel),
		slog.String("tts_primary_model", cfg.TTS.Model),
		slog.String("infer_socket", cfg.Inference.SocketPath),
		slog.String("config_hash", cfg.ExperimentConfig().Hash()),
		slog.Float64("responsiveness", cfg.EffectiveResponsiveness()),
		slog.Int("max_calls", cfg.Server.MaxCalls),
	}
	log.LogAttrs(ctx, slog.LevelInfo, "voxflow_listening", attrs...)
}
