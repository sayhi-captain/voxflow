// Package live runs real calls: a client streams mono PCM16 microphone audio
// in; the server runs VAD -> endpointing -> ASR/LLM/TTS and streams paced 20 ms
// PCM16 frames back, plus JSON control messages (transcripts, timeline events).
// Every transport (WebSocket, WebRTC, Twilio) is a CallTransport driven by the
// same RunTransportCall pipeline; the kernel always runs at 16 kHz and wire
// rates are negotiated at the edge.
//
// WebSocket wire protocol (/ws?lang=&token=&in_hz=&out_hz=):
//
//	in_hz / out_hz  optional wire sample rates (8000..48000, default 16000) for
//	                client->server and server->client audio; the server resamples.
//	client -> server  binary: PCM16LE mono at in_hz, any packet size <= 64 KiB
//	                  text:   {"type":"client_meta","mic_hz":48000,"play_hz":16000,"aec":true,"ns":true,"agc":true,"resampler":"fir-lpf-linear"}
//	                          {"type":"set_language","language":"en-US"}
//	                          {"type":"playout_ack","gen_id":4,"played_samples":19200}  (16 kHz unless "sample_rate" is given)
//	                          {"type":"hangup"}
//	server -> client  text:   {"type":"ready","sample_rate":16000,"in_hz":16000,"frame_ms":20}
//	                          {"type":"transcript","role":"user|agent","text":"..."}
//	                          {"type":"playout_control","action":"duck|resume|flush","gen_id":4}
//	                          {"type":"event","event":{telemetry.Event}}
//	                          {"type":"error","message":"..."}
//	                  binary: one 20 ms PCM16LE frame of agent audio at out_hz
package live

import (
	"context"
	"log/slog"
	"net/http"
	"sync"
	"sync/atomic"
	"time"

	"github.com/sayhi-captain/voxflow/internal/arbiter"
	"github.com/sayhi-captain/voxflow/internal/chunker"
	"github.com/sayhi-captain/voxflow/internal/clock"
	"github.com/sayhi-captain/voxflow/internal/experiment"
	"github.com/sayhi-captain/voxflow/internal/pacer"
	"github.com/sayhi-captain/voxflow/internal/provider"
	"github.com/sayhi-captain/voxflow/internal/session"
	"github.com/sayhi-captain/voxflow/internal/telemetry"
	"github.com/sayhi-captain/voxflow/internal/vad"
	"github.com/sayhi-captain/voxflow/internal/ws"
)

const (
	dynamicHesitationMs = 1200
	dynamicTerminalMs   = 450
)

// ASR is a per-call streaming recognizer that can be closed.
type ASR interface {
	provider.StreamingASR
	Close() error
}

// Config wires a Server.
type Config struct {
	Experiment experiment.Config
	System     string

	// DefaultLanguage is used when the client does not specify ?lang= on /ws.
	DefaultLanguage string
	// NewASRWithLang opens a recognizer configured for lang. Preferred over NewASR.
	NewASRWithLang func(ctx context.Context, lang string) (ASR, error)
	// NewFallbackASRWithLang opens an optional secondary ASR provider when
	// primary ASR reconnect attempts are exhausted.
	NewFallbackASRWithLang func(ctx context.Context, lang string) (ASR, error)
	// NewASR opens a recognizer for one call (used when NewASRWithLang is nil).
	NewASR func(ctx context.Context) (ASR, error)
	LLM    provider.LLM
	TTS    provider.StreamingTTS

	// Tools, ToolExecutor, MaxToolRounds, and ToolTimeout wire optional
	// interruptible function calling into every live session.
	Tools         []provider.ToolDef
	ToolExecutor  provider.ToolExecutor
	MaxToolRounds int
	ToolTimeout   time.Duration

	// NewVADModel builds the per-call VAD model strategy (defaults to energy).
	NewVADModel func() (vad.Model, error)
	// NewEndpoint builds the per-call endpointing strategy (defaults to dynamic lexical).
	NewEndpoint func() (arbiter.Endpoint, error)
	// Predictor, if set, is wired into session.Deps.Predictor for dynamic_prob.
	Predictor provider.TurnPredictor
	// Backchannel, if set, classifies overlap speech during Speaking / InterruptPending.
	Backchannel provider.BackchannelClassifier
	// BargeCfg configures full-duplex barge-in arbitration (zero uses Experiment.Barge).
	BargeCfg arbiter.BargeConfig
	// Capabilities records active capability identifiers for structured call logs.
	Capabilities session.Capabilities
	// ChunkerCfg configures streaming TTS sentence chunking (zero = defaults).
	ChunkerCfg chunker.Config
	// EnablePrefetch starts a side-effect-free speculative LLM stream when
	// eou_prob >= Experiment.Endpoint.PPrefetch during EvaluatingEOU.
	EnablePrefetch bool
	// Fillers supplies pre-synthesized 16 kHz mono PCM16 filler clips.
	Fillers *session.FillerManager
	// FillerDelayMs waits this long after TurnCommitted before playing a filler (0 disables).
	FillerDelayMs int
	// MaxHistory bounds conversation messages sent to the LLM (zero = default).
	MaxHistory int
	// PostPlaybackEchoGuardMs ignores trailing ASR echo after TTS playback (zero = default).
	PostPlaybackEchoGuardMs int
	// AgentHangupDrain waits for queued farewell audio before closing (default 1500ms).
	AgentHangupDrain time.Duration
	// OtherHangupDrain waits briefly before closing on silence_timeout (default 150ms).
	OtherHangupDrain time.Duration

	// Pacer is the shared egress pacer and PacerClock the clock it is run
	// with; the server only registers/removes calls on it.
	Pacer      *pacer.Pacer
	PacerClock clock.Clock

	MaxCalls int           // concurrent calls (default 2)
	MaxCall  time.Duration // hard limit per call (default 10 min)
	// MaxSilenceTimeouts ends a call after this many consecutive no-speech
	// timeout windows without user speech (0 disables).
	MaxSilenceTimeouts int
	// Token, if set, must be supplied as ?token= on /ws.
	Token string
	// CheckOrigin overrides the default same-origin check (tests).
	CheckOrigin func(r *http.Request) bool
	// Prom, if set, records live Prometheus call and stage-latency metrics.
	Prom *telemetry.PromRegistry
	Log  *slog.Logger
}

// Server accepts calls.
type Server struct {
	cfg    Config
	sem    chan struct{}
	nextID atomic.Uint32
	up     ws.Upgrader
	log    *slog.Logger

	drainMu     sync.Mutex
	draining    atomic.Bool
	activeWg    sync.WaitGroup
	callsMu     sync.Mutex
	callCancels map[uint32]context.CancelFunc
}

// New validates cfg and returns a Server.
func New(cfg Config) (*Server, error) {
	if err := cfg.Experiment.Validate(); err != nil {
		return nil, err
	}
	if cfg.MaxCalls <= 0 {
		cfg.MaxCalls = 2
	}
	if cfg.MaxCall <= 0 {
		cfg.MaxCall = 10 * time.Minute
	}
	if cfg.DefaultLanguage == "" {
		cfg.DefaultLanguage = "en-US"
	}
	if cfg.AgentHangupDrain <= 0 {
		cfg.AgentHangupDrain = 1500 * time.Millisecond
	}
	if cfg.OtherHangupDrain <= 0 {
		cfg.OtherHangupDrain = 150 * time.Millisecond
	}
	if cfg.Log == nil {
		cfg.Log = slog.Default()
	}
	return &Server{
		cfg: cfg, sem: make(chan struct{}, cfg.MaxCalls), log: cfg.Log,
		up:          ws.Upgrader{CheckOrigin: cfg.CheckOrigin, MaxMessage: 64 << 10},
		callCancels: make(map[uint32]context.CancelFunc),
	}, nil
}

// ServeWS is the /ws handler. It blocks for the duration of the call.
func (s *Server) ServeWS(w http.ResponseWriter, r *http.Request) {
	if !s.AuthorizeRequest(r) {
		http.Error(w, "unauthorized", http.StatusUnauthorized)
		return
	}
	release, ok := s.TryAcquireCall()
	if !ok {
		http.Error(w, "too many concurrent calls", http.StatusServiceUnavailable)
		return
	}
	defer release()
	conn, err := s.up.Accept(w, r)
	if err != nil {
		return
	}
	q := r.URL.Query()
	tr := newWSTransport(conn)
	s.RunTransportCall(context.WithoutCancel(r.Context()), WithWireRates(tr, ParseWireHz(q.Get("in_hz")), ParseWireHz(q.Get("out_hz"))), s.ResolveLanguage(r))
}
