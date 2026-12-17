// Command server runs live voice calls over WebSocket with Deepgram (ASR),
// OpenAI (LLM) and Cartesia (TTS) on the fixed-silence endpoint arm.
//
// Configuration is by environment variable; see README.md.
package main

import (
	"context"
	"errors"
	"fmt"
	"io/fs"
	"log/slog"
	"net"
	"net/http"
	"os"
	"os/signal"
	"strconv"
	"strings"
	"syscall"
	"time"

	"github.com/sayhi-captain/voxflow/internal/clock"
	"github.com/sayhi-captain/voxflow/internal/experiment"
	"github.com/sayhi-captain/voxflow/internal/live"
	"github.com/sayhi-captain/voxflow/internal/pacer"
	"github.com/sayhi-captain/voxflow/internal/provider/cartesia"
	"github.com/sayhi-captain/voxflow/internal/provider/deepgram"
	"github.com/sayhi-captain/voxflow/internal/provider/openai"
	"github.com/sayhi-captain/voxflow/web"
)

const defaultSystem = "You are Vox, a friendly voice assistant on a phone call. If asked your name, say you are Vox. " +
	"Reply in one to three short spoken sentences. Plain text only: no lists, markdown, emoji or URLs. " +
	"If you did not understand, ask a brief clarifying question."

func main() {
	if err := run(); err != nil {
		fmt.Fprintln(os.Stderr, "server:", err)
		os.Exit(1)
	}
}

func env(key, def string) string {
	if v := strings.TrimSpace(os.Getenv(key)); v != "" {
		return v
	}
	return def
}

func envInt(key string, def int) (int, error) {
	v := strings.TrimSpace(os.Getenv(key))
	if v == "" {
		return def, nil
	}
	n, err := strconv.Atoi(v)
	if err != nil {
		return 0, fmt.Errorf("%s: %w", key, err)
	}
	return n, nil
}

func run() error {
	var missing []string
	need := func(key string) string {
		v := strings.TrimSpace(os.Getenv(key))
		if v == "" {
			missing = append(missing, key)
		}
		return v
	}
	dgKey, oaKey, oaModel := need("DEEPGRAM_API_KEY"), need("OPENAI_API_KEY"), need("OPENAI_MODEL")
	cKey, cVoice := need("CARTESIA_API_KEY"), need("CARTESIA_VOICE_ID")
	if len(missing) > 0 {
		return fmt.Errorf("missing required environment: %s", strings.Join(missing, ", "))
	}

	addr := env("VOXFLOW_ADDR", "127.0.0.1:8080")
	fixedMs, err := envInt("VOXFLOW_FIXED_SILENCE_MS", 500)
	if err != nil {
		return err
	}
	minSpeech, err := envInt("VOXFLOW_MIN_SPEECH_MS", 96)
	if err != nil {
		return err
	}
	maxCalls, err := envInt("VOXFLOW_MAX_CALLS", 2)
	if err != nil {
		return err
	}
	maxMin, err := envInt("VOXFLOW_MAX_CALL_MINUTES", 10)
	if err != nil {
		return err
	}

	cfg := experiment.Default()
	cfg.Endpoint.FixedSilenceMs = fixedMs
	cfg.VAD.MinSpeechMs = minSpeech
	cfg.Providers.MockRouteMs = 0
	if err := cfg.Validate(); err != nil {
		return err
	}

	log := slog.New(slog.NewTextHandler(os.Stderr, nil))
	llm, err := openai.New(openai.Config{
		APIKey: oaKey, Model: oaModel, BaseURL: env("OPENAI_BASE_URL", ""),
		OnTiming: func(t openai.Timing) {
			log.Info("llm timing", "model", oaModel,
				"reused_conn", t.ReusedConn, "connect_ms", t.Connect.Milliseconds(),
				"headers_ms", t.Headers.Milliseconds(), "first_token_ms", t.FirstToken.Milliseconds(),
				"total_ms", t.Total.Milliseconds(), "status", t.Status, "ok", t.CompletedOK)
		},
	})
	if err != nil {
		return err
	}
	tts, err := cartesia.New(cartesia.Config{
		APIKey: cKey, VoiceID: cVoice, Model: env("CARTESIA_MODEL", ""), Version: env("CARTESIA_VERSION", ""),
	})
	if err != nil {
		return err
	}
	defer tts.Close()

	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()

	pc := clock.NewReal()
	pw := pacer.New()
	go pw.Run(ctx, pc)

	srv, err := live.New(live.Config{
		Experiment: cfg,
		System:     env("VOXFLOW_SYSTEM_PROMPT", defaultSystem),
		NewASR: func(ctx context.Context) (live.ASR, error) {
			return deepgram.Dial(ctx, deepgram.Config{
				APIKey: dgKey, Model: env("DEEPGRAM_MODEL", ""), Language: env("DEEPGRAM_LANGUAGE", ""),
			})
		},
		LLM:        llm,
		TTS:        tts,
		Pacer:      pw,
		PacerClock: pc,
		MaxCalls:   maxCalls,
		MaxCall:    time.Duration(maxMin) * time.Minute,
		Token:      os.Getenv("VOXFLOW_TOKEN"),
		Log:        log,
	})
	if err != nil {
		return err
	}

	static, err := fs.Sub(web.FS, ".")
	if err != nil {
		return err
	}
	mux := http.NewServeMux()
	mux.Handle("/", http.FileServer(http.FS(static)))
	mux.HandleFunc("/ws", srv.ServeWS)
	mux.HandleFunc("/healthz", func(w http.ResponseWriter, _ *http.Request) { fmt.Fprintln(w, "ok") })

	host, _, _ := net.SplitHostPort(addr)
	if ip := net.ParseIP(host); host != "localhost" && (ip == nil || !ip.IsLoopback()) && os.Getenv("VOXFLOW_TOKEN") == "" {
		log.Warn("listening on a non-loopback address without VOXFLOW_TOKEN: anyone who can reach it can spend your API credits")
	}

	hs := &http.Server{Addr: addr, Handler: mux, ReadHeaderTimeout: 10 * time.Second}
	errc := make(chan error, 1)
	go func() { errc <- hs.ListenAndServe() }()
	log.Info("voxflow listening", "addr", "http://"+addr, "fixed_silence_ms", fixedMs, "max_calls", maxCalls)

	select {
	case err := <-errc:
		if !errors.Is(err, http.ErrServerClosed) {
			return err
		}
	case <-ctx.Done():
		sctx, c := context.WithTimeout(context.Background(), 5*time.Second)
		defer c()
		_ = hs.Shutdown(sctx)
	}
	return nil
}
