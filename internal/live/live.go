// Package live runs real calls over WebSocket: a browser streams 16 kHz mono
// PCM16 microphone audio in; the server runs VAD -> dynamic-silence endpointing
// -> ASR/LLM/TTS and streams paced 20 ms PCM16 frames back, plus JSON control
// messages (transcripts, timeline events) for the test client's panel.
//
// Wire protocol (/ws):
//
//	client -> server  binary: PCM16LE mono 16 kHz, any packet size <= 64 KiB
//	                  text:   {"type":"client_meta","mic_hz":48000,"play_hz":16000,"aec":true,"ns":true,"agc":true,"resampler":"fir-lpf-linear"}
//	                          {"type":"set_language","language":"en-US"}
//	                          {"type":"playout_ack","gen_id":4,"played_samples":19200}
//	                          {"type":"hangup"}
//	server -> client  text:   {"type":"ready","sample_rate":16000,"frame_ms":20}
//	                          {"type":"transcript","role":"user|agent","text":"..."}
//	                          {"type":"playout_control","action":"duck|resume|flush","gen_id":4}
//	                          {"type":"event","event":{telemetry.Event}}
//	                          {"type":"error","message":"..."}
//	                  binary: one 20 ms PCM16LE frame (640 bytes) of agent audio
package live

import (
	"context"
	"crypto/subtle"
	"encoding/binary"
	"encoding/json"
	"errors"
	"io"
	"log/slog"
	"net/http"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/sayhi-captain/voxflow/internal/arbiter"
	"github.com/sayhi-captain/voxflow/internal/audio"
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
	// NewASR opens a recognizer for one call (used when NewASRWithLang is nil).
	NewASR func(ctx context.Context) (ASR, error)
	LLM    provider.LLM
	TTS    provider.StreamingTTS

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
	// AgentHangupDrain waits for queued farewell audio before closing (default 650ms).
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
	Log         *slog.Logger
}

// Server accepts calls.
type Server struct {
	cfg    Config
	sem    chan struct{}
	nextID atomic.Uint32
	up     ws.Upgrader
	log    *slog.Logger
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
		cfg.AgentHangupDrain = 650 * time.Millisecond
	}
	if cfg.OtherHangupDrain <= 0 {
		cfg.OtherHangupDrain = 150 * time.Millisecond
	}
	if cfg.Log == nil {
		cfg.Log = slog.Default()
	}
	return &Server{
		cfg: cfg, sem: make(chan struct{}, cfg.MaxCalls), log: cfg.Log,
		up: ws.Upgrader{CheckOrigin: cfg.CheckOrigin, MaxMessage: 64 << 10},
	}, nil
}

func isValidLanguage(s string) bool {
	if s == "multi" {
		return true
	}
	if len(s) < 2 || len(s) > 12 {
		return false
	}
	parts := strings.Split(s, "-")
	if len(parts) > 2 {
		return false
	}
	for i, p := range parts {
		if len(p) < 2 || len(p) > 5 {
			return false
		}
		for j := 0; j < len(p); j++ {
			ch := p[j]
			isLetter := (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z')
			isDigit := ch >= '0' && ch <= '9'
			if !isLetter && !(i == 1 && isDigit) {
				return false
			}
		}
	}
	return true
}

func (s *Server) openASR(ctx context.Context, lang string) (ASR, error) {
	if s.cfg.NewASRWithLang != nil {
		return s.cfg.NewASRWithLang(ctx, lang)
	}
	if s.cfg.NewASR != nil {
		return s.cfg.NewASR(ctx)
	}
	return nil, errors.New("asr factory not configured")
}

// switchableASR wraps a live ASR connection so it can be hot-swapped mid-call
// (for example when the user switches recognition language) without tearing
// down the session or closing the shared results channel.
type switchableASR struct {
	mu      sync.Mutex
	cur     ASR
	closed  bool
	results chan provider.ASRResult
	wg      sync.WaitGroup
}

func newSwitchableASR(initial ASR) *switchableASR {
	sw := &switchableASR{
		cur:     initial,
		results: make(chan provider.ASRResult, 256),
	}
	sw.startForwarder(initial)
	return sw
}

func (sw *switchableASR) startForwarder(a ASR) {
	sw.wg.Add(1)
	go func() {
		defer sw.wg.Done()
		for r := range a.Results() {
			sw.mu.Lock()
			active := !sw.closed && sw.cur == a
			sw.mu.Unlock()
			if !active {
				continue
			}
			sw.results <- r
		}
	}()
}

func (sw *switchableASR) Push(pcm []byte, pts int64) error {
	sw.mu.Lock()
	a := sw.cur
	closed := sw.closed
	sw.mu.Unlock()
	if closed || a == nil {
		return nil
	}
	return a.Push(pcm, pts)
}

func (sw *switchableASR) Finalize(ctx context.Context) error {
	sw.mu.Lock()
	a := sw.cur
	closed := sw.closed
	sw.mu.Unlock()
	if closed || a == nil {
		return nil
	}
	return a.Finalize(ctx)
}

func (sw *switchableASR) Results() <-chan provider.ASRResult { return sw.results }

func (sw *switchableASR) Swap(next ASR) {
	sw.mu.Lock()
	if sw.closed {
		sw.mu.Unlock()
		_ = next.Close()
		return
	}
	prev := sw.cur
	sw.cur = next
	sw.startForwarder(next)
	if prev != nil {
		sw.wg.Add(1)
		go func() {
			defer sw.wg.Done()
			_ = prev.Close()
		}()
	}
	sw.mu.Unlock()
}

func (sw *switchableASR) Close() error {
	sw.mu.Lock()
	if sw.closed {
		sw.mu.Unlock()
		return nil
	}
	sw.closed = true
	cur := sw.cur
	sw.mu.Unlock()
	var err error
	if cur != nil {
		err = cur.Close()
	}
	sw.wg.Wait()
	close(sw.results)
	return err
}

// ServeWS is the /ws handler. It blocks for the duration of the call.
func (s *Server) ServeWS(w http.ResponseWriter, r *http.Request) {
	if s.cfg.Token != "" &&
		subtle.ConstantTimeCompare([]byte(r.URL.Query().Get("token")), []byte(s.cfg.Token)) != 1 {
		http.Error(w, "unauthorized", http.StatusUnauthorized)
		return
	}
	lang := strings.TrimSpace(r.URL.Query().Get("lang"))
	if !isValidLanguage(lang) {
		lang = s.cfg.DefaultLanguage
	}
	select {
	case s.sem <- struct{}{}:
		defer func() { <-s.sem }()
	default:
		http.Error(w, "too many concurrent calls", http.StatusServiceUnavailable)
		return
	}
	conn, err := s.up.Accept(w, r)
	if err != nil {
		return
	}
	id := s.nextID.Add(1)
	callLog := s.log.With(slog.Int64("call_id", int64(id)))
	startAttrs := append([]slog.Attr{
		slog.String("remote", conn.RemoteAddr().String()),
		slog.String("language", lang),
	}, s.cfg.Capabilities.LogAttrs()...)
	callLog.LogAttrs(r.Context(), slog.LevelInfo, "call_started", startAttrs...)
	s.runCall(id, conn, lang, callLog)
}

// outbound is one queued write; all socket writes go through a single writer
// goroutine so a slow client can never block the shared pacer or the session.
type outbound struct {
	binary bool
	data   []byte
}

type call struct {
	conn    *ws.Conn
	out     chan outbound
	dropped atomic.Uint64
}

// sendJSON enqueues a control message; dropped (never blocks) if the client is behind.
func (c *call) sendJSON(v any) {
	b, err := json.Marshal(v)
	if err != nil {
		return
	}
	select {
	case c.out <- outbound{data: b}:
	default:
		c.dropped.Add(1)
	}
}

type recorder struct {
	c   *call
	log *slog.Logger
}

func (r recorder) Emit(e telemetry.Event) {
	if e.Type == telemetry.InferenceDegraded {
		comp, _ := e.Payload["component"].(string)
		errMsg, _ := e.Payload["error"].(string)
		r.log.LogAttrs(context.Background(), slog.LevelWarn, "inference_degraded",
			slog.Uint64("turn", e.TurnID),
			slog.Uint64("gen", e.GenID),
			slog.String("component", comp),
			slog.String("err", errMsg),
		)
	}
	r.c.sendJSON(struct {
		Type  string          `json:"type"`
		Event telemetry.Event `json:"event"`
	}{"event", e})
}

type callRunner struct {
	srv   *Server
	id    uint32
	c     *call
	start time.Time
	log   *slog.Logger

	ctx    context.Context
	cancel context.CancelFunc
	wg     sync.WaitGroup

	hangupCh     chan string
	hangupMu     sync.Mutex
	hangupReason string
}

func (s *Server) runCall(id uint32, conn *ws.Conn, initialLang string, log *slog.Logger) {
	ctx, cancel := context.WithTimeout(context.Background(), s.cfg.MaxCall)
	defer cancel()

	r := &callRunner{
		srv:      s,
		id:       id,
		c:        &call{conn: conn, out: make(chan outbound, 512)},
		start:    time.Now(),
		log:      log,
		ctx:      ctx,
		cancel:   cancel,
		hangupCh: make(chan string, 1),
	}
	r.startWriter()

	rawASR, err := s.openASR(ctx, initialLang)
	if err != nil {
		r.failASRConnect(err)
		return
	}
	asr := newSwitchableASR(rawASR)

	policy, err := r.buildEndpointPolicy()
	if err != nil {
		log.LogAttrs(ctx, slog.LevelError, "endpoint_strategy_failed", slog.String("err", err.Error()))
		_ = asr.Close()
		cancel()
		r.wg.Wait()
		_ = conn.CloseWith(ws.CloseInternalFail, "endpoint unavailable")
		return
	}

	ring := audio.NewRing(audio.RawRingSamples, 0) // raw branch (design 4.1 item 5)
	var ringMu sync.Mutex
	rawAudio := func(maxSamples int) []int16 {
		if maxSamples <= 0 {
			return nil
		}
		ringMu.Lock()
		defer ringMu.Unlock()
		buf := make([]int16, maxSamples)
		n, _ := ring.ReadLast(buf)
		return buf[:n]
	}

	clk := clock.NewAnchored()
	sess := r.newSession(clk, policy, asr, initialLang, rawAudio)
	sess.Start(nil)
	r.startAutoHangup()
	r.warmProvider("tts", s.cfg.TTS)
	r.warmProvider("llm", s.cfg.LLM)
	s.cfg.Pacer.Add(id, s.cfg.PacerClock.Now(), func(pacer.Due) { sess.PumpFrame() })

	asrDone := startASRForwarder(asr, sess)
	ep := s.cfg.Experiment.Endpoint
	r.c.sendJSON(map[string]any{
		"type":        "ready",
		"sample_rate": audio.SampleRate,
		"frame_ms":    20,
		"language":    initialLang,
		"capabilities": map[string]any{
			"vad":            s.cfg.Capabilities.VAD,
			"endpoint":       s.cfg.Capabilities.Endpoint,
			"barge_in":       s.cfg.Capabilities.BargeIn,
			"asr":            s.cfg.Capabilities.ASR,
			"llm":            s.cfg.Capabilities.LLM,
			"tts":            s.cfg.Capabilities.TTS,
			"t_trigger_ms":   ep.TTriggerMs,
			"fixed_ms":       ep.FixedSilenceMs,
			"w_min_ms":       ep.WMinMs,
			"w_max_ms":       ep.WMaxMs,
			"w_max_digit_ms": ep.WMaxDigitMs,
			"p_hi":           ep.PHi,
			"p_lo":           ep.PLo,
		},
	})

	ing := &callIngester{
		srv:     s,
		c:       r.c,
		sess:    sess,
		asr:     asr,
		curLang: initialLang,
		clk:     clk,
		log:     log,
		ring:    ring,
		ringMu:  &ringMu,
	}
	ingestErr := ing.run(ctx, s.cfg.Experiment)

	s.cfg.Pacer.Remove(id)
	sess.Close()
	_ = asr.Close()
	<-asrDone
	cancel()
	r.wg.Wait()
	r.logCallEnded(sess.Stats(), ingestErr)
	_ = conn.Close()
}

func (r *callRunner) startWriter() {
	r.wg.Add(1)
	go func() {
		defer r.wg.Done()
		for {
			select {
			case m := <-r.c.out:
				var err error
				if m.binary {
					err = r.c.conn.WriteBinary(m.data)
				} else {
					err = r.c.conn.WriteText(string(m.data))
				}
				if err != nil {
					r.cancel()
					return
				}
			case <-r.ctx.Done():
				return
			}
		}
	}()
}

func (r *callRunner) failASRConnect(err error) {
	r.log.LogAttrs(r.ctx, slog.LevelError, "asr_connect_failed", slog.String("err", err.Error()))
	r.c.sendJSON(map[string]string{"type": "error", "message": "speech recognition unavailable: " + err.Error()})
	flushTimer := time.NewTimer(200 * time.Millisecond)
	select {
	case <-flushTimer.C:
	case <-r.ctx.Done():
	}
	flushTimer.Stop()
	r.cancel()
	r.wg.Wait()
	_ = r.c.conn.CloseWith(ws.CloseInternalFail, "asr unavailable")
	r.log.LogAttrs(context.Background(), slog.LevelInfo, "call_ended",
		slog.String("hangup_reason", ""),
		slog.String("close_reason", "asr_unavailable"),
		slog.Int64("duration_ms", time.Since(r.start).Milliseconds()),
		slog.Uint64("turns_answered", 0),
		slog.Uint64("cancelled", 0),
		slog.Uint64("discarded_empty", 0),
	)
}

func (r *callRunner) buildEndpointPolicy() (arbiter.Endpoint, error) {
	if r.srv.cfg.NewEndpoint != nil {
		return r.srv.cfg.NewEndpoint()
	}
	return arbiter.NewDynamic(
		clock.MsToSamples(int64(r.srv.cfg.Experiment.Endpoint.FixedSilenceMs)),
		clock.MsToSamples(dynamicHesitationMs),
		clock.MsToSamples(dynamicTerminalMs),
	), nil
}

func (r *callRunner) newSession(clk *clock.Anchored, policy arbiter.Endpoint, asr *switchableASR, initialLang string, rawAudio func(int) []int16) *session.Session {
	s := r.srv
	sessionLang := ""
	if s.cfg.NewASRWithLang != nil {
		sessionLang = initialLang
	}
	frameBytes := 2 * audio.Frame20ms
	return session.New(session.Deps{
		ID:                      r.id,
		Clock:                   clk,
		Cfg:                     s.cfg.Experiment,
		Policy:                  policy,
		ASR:                     asr,
		Predictor:               s.cfg.Predictor,
		Backchannel:             s.cfg.Backchannel,
		BargeCfg:                s.cfg.BargeCfg,
		RawAudio:                rawAudio,
		LLM:                     s.cfg.LLM,
		STTS:                    s.cfg.TTS,
		Log:                     r.log,
		Caps:                    s.cfg.Capabilities,
		System:                  s.cfg.System,
		Language:                sessionLang,
		RequireText:             true,
		MaxSilenceTimeouts:      s.cfg.MaxSilenceTimeouts,
		MaxHistory:              s.cfg.MaxHistory,
		PostPlaybackEchoGuardMs: s.cfg.PostPlaybackEchoGuardMs,
		ChunkerCfg:              s.cfg.ChunkerCfg,
		EnablePrefetch:          s.cfg.EnablePrefetch,
		Fillers:                 s.cfg.Fillers,
		FillerDelayMs:           s.cfg.FillerDelayMs,
		OnHangup: func(reason string) {
			select {
			case r.hangupCh <- reason:
			default:
			}
		},
		Rec: recorder{r.c, r.log},
		OnText: func(role, text string) {
			r.c.sendJSON(map[string]string{"type": "transcript", "role": role, "text": text})
		},
		OnTextDelta: func(role, delta string) {
			r.c.sendJSON(map[string]string{"type": "transcript_delta", "role": role, "text": delta})
		},
		OnPlayoutControl: func(ctrl session.PlayoutControl) {
			msg := map[string]any{
				"type":   "playout_control",
				"action": ctrl.Action,
				"gen_id": ctrl.GenID,
			}
			if ctrl.Gain > 0 {
				msg["gain"] = ctrl.Gain
			}
			if ctrl.RampMs > 0 {
				msg["ramp_ms"] = ctrl.RampMs
			}
			if ctrl.FadeOutMs > 0 {
				msg["fade_out_ms"] = ctrl.FadeOutMs
			}
			r.c.sendJSON(msg)
		},
		Out: func(frame []int16) {
			// Called from the pacer goroutine: copy and enqueue, never block.
			b := make([]byte, frameBytes)
			for i, v := range frame {
				binary.LittleEndian.PutUint16(b[2*i:], uint16(v))
			}
			select {
			case r.c.out <- outbound{binary: true, data: b}:
			default:
				r.c.dropped.Add(1)
			}
		},
	})
}

// startAutoHangup handles automatic hangup initiated by the session (farewell
// complete or repeated silence timeout): notify the client, let queued farewell
// audio finish draining, then cancel ctx so ingest exits cleanly.
func (r *callRunner) startAutoHangup() {
	r.wg.Add(1)
	go func() {
		defer r.wg.Done()
		select {
		case reason := <-r.hangupCh:
			r.hangupMu.Lock()
			r.hangupReason = reason
			r.hangupMu.Unlock()
			r.log.LogAttrs(r.ctx, slog.LevelInfo, "auto_hangup", slog.String("hangup_reason", reason))
			r.c.sendJSON(map[string]string{"type": "call_end", "reason": reason})
			delay := r.srv.cfg.OtherHangupDrain
			if reason == "agent_hangup" {
				delay = r.srv.cfg.AgentHangupDrain
			}
			timer := time.NewTimer(delay)
			defer timer.Stop()
			select {
			case <-timer.C:
			case <-r.ctx.Done():
			}
			r.cancel()
		case <-r.ctx.Done():
		}
	}()
}

// warmProvider opens TTS/LLM connections early so the first reply skips handshake latency.
func (r *callRunner) warmProvider(name string, v any) {
	w, ok := v.(interface{ Warm(context.Context) error })
	if !ok {
		return
	}
	r.wg.Add(1)
	go func() {
		defer r.wg.Done()
		wctx, wcancel := context.WithTimeout(r.ctx, 10*time.Second)
		defer wcancel()
		if err := w.Warm(wctx); err != nil && !errors.Is(err, context.Canceled) {
			r.log.LogAttrs(wctx, slog.LevelWarn, "provider_warmup_failed",
				slog.String("component", name),
				slog.String("err", err.Error()),
			)
		}
	}()
}

func startASRForwarder(asr *switchableASR, sess *session.Session) <-chan struct{} {
	done := make(chan struct{})
	go func() {
		defer close(done)
		for res := range asr.Results() {
			sess.OnASR(res)
		}
	}()
	return done
}

func (r *callRunner) logCallEnded(stats session.Stats, ingestErr error) {
	r.hangupMu.Lock()
	hReason := r.hangupReason
	r.hangupMu.Unlock()
	closeReason := "hangup"
	if ingestErr != nil {
		if hReason != "" && errors.Is(ingestErr, context.Canceled) {
			closeReason = hReason
		} else {
			closeReason = ingestErr.Error()
		}
	}
	if n := r.c.dropped.Load(); n > 0 {
		r.log.LogAttrs(context.Background(), slog.LevelWarn, "outbound_messages_dropped", slog.Uint64("count", n))
	}
	endAttrs := append(r.srv.cfg.Capabilities.StrategyAttrs(),
		slog.String("hangup_reason", hReason),
		slog.String("close_reason", closeReason),
		slog.Int64("duration_ms", time.Since(r.start).Milliseconds()),
		slog.Uint64("turns_answered", stats.TurnsAnswered),
		slog.Uint64("cancelled", stats.Cancelled),
		slog.Uint64("discarded_empty", stats.DiscardedEmpty),
	)
	r.log.LogAttrs(context.Background(), slog.LevelInfo, "call_ended", endAttrs...)
}

type callIngester struct {
	srv     *Server
	c       *call
	sess    *session.Session
	asr     *switchableASR
	curLang string
	clk     *clock.Anchored
	log     *slog.Logger

	vadModel       vad.Model
	eng            *vad.TickEngine
	rf             *audio.Reframer
	ring           *audio.Ring
	ringMu         *sync.Mutex
	batch          []vad.Block
	pts            int64
	samples        []int16
	silenceBuf     []byte
	silenceSamples []int16
}

func (in *callIngester) initVAD(cfg experiment.Config) error {
	var vadModel vad.Model
	if in.srv.cfg.NewVADModel != nil {
		var err error
		vadModel, err = in.srv.cfg.NewVADModel()
		if err != nil {
			return err
		}
	} else {
		vadModel = vad.NewEnergyModel(cfg.VAD.EnergyCenterDB, cfg.VAD.EnergySlopeDB)
	}
	in.vadModel = vadModel
	in.eng = vad.NewEngine(
		vadModel,
		vad.Config{PosThreshold: cfg.VAD.PosThreshold, NegThreshold: cfg.VAD.NegThreshold, MinSilenceMs: cfg.VAD.MinSilenceMs, MinSpeechMs: cfg.VAD.MinSpeechMs},
	)
	in.rf = audio.NewReframer(audio.VADBlock)
	if in.ring == nil {
		in.ring = audio.NewRing(audio.RawRingSamples, 0) // raw branch (design 4.1 item 5)
	}
	in.batch = make([]vad.Block, 1)
	return nil
}

func (in *callIngester) closeVAD() {
	if in.eng != nil {
		in.eng.Release(0)
	}
	if c, ok := in.vadModel.(io.Closer); ok {
		_ = c.Close()
	}
}

func (in *callIngester) onBlock(blockPts int64, block []int16) {
	if in.ringMu != nil {
		in.ringMu.Lock()
		in.ring.Write(block)
		in.ringMu.Unlock()
	} else {
		in.ring.Write(block)
	}
	in.sess.OnMicBlock(block)
	in.batch[0] = vad.Block{Session: 0, PtsSamples: blockPts, Samples: block}
	in.sess.OnVAD(in.eng.ProcessTick(in.batch)[0])
	in.sess.Tick()
}

func (in *callIngester) run(ctx context.Context, cfg experiment.Config) error {
	if err := in.initVAD(cfg); err != nil {
		return err
	}
	defer in.closeVAD()
	// Unblock ReadMessage when the call's context ends (timeout or write failure).
	stop := context.AfterFunc(ctx, func() { _ = in.c.conn.SetReadDeadline(time.Unix(1, 0)) })
	defer stop()

	for {
		_ = in.c.conn.SetReadDeadline(time.Now().Add(15 * time.Second))
		op, data, err := in.c.conn.ReadMessage()
		if err != nil {
			if ctx.Err() != nil {
				return ctx.Err()
			}
			return err
		}
		switch op {
		case ws.OpBinary:
			if err := in.handleAudioFrame(ctx, data); err != nil {
				return err
			}
		case ws.OpText:
			if in.handleControlMessage(ctx, data) {
				return nil
			}
		}
	}
}

func (in *callIngester) handleAudioFrame(ctx context.Context, data []byte) error {
	if len(data) == 0 || len(data)%2 != 0 {
		return nil
	}
	nSamples := len(data) / 2
	if cap(in.samples) < nSamples {
		in.samples = make([]int16, nSamples)
	}
	in.samples = in.samples[:nSamples]
	for i := range in.samples {
		in.samples[i] = int16(binary.LittleEndian.Uint16(data[2*i:]))
	}
	asrData, vadSamples := in.muteWhileSpeaking(data, in.samples)
	if err := in.asr.Push(asrData, in.pts); err != nil {
		in.log.LogAttrs(ctx, slog.LevelWarn, "asr_write_failed", slog.String("err", err.Error()))
		in.c.sendJSON(map[string]string{"type": "error", "message": "speech recognition connection lost"})
		return err
	}
	in.clk.Anchor(in.pts + int64(len(in.samples))) // stream time = end of this packet
	_ = in.rf.Push(in.pts, vadSamples, in.onBlock)
	in.pts += int64(len(in.samples))
	return nil
}

func (in *callIngester) muteWhileSpeaking(data []byte, samples []int16) ([]byte, []int16) {
	if !in.sess.IsSpeaking() || in.sess.IsBargeInEnabled() {
		return data, samples
	}
	// Half-duplex fallback (barge-in disabled): send silence to ASR and VAD
	// while agent audio is playing so speaker echo never triggers turns.
	if len(in.silenceBuf) < len(data) {
		in.silenceBuf = make([]byte, len(data))
	}
	if len(in.silenceSamples) < len(samples) {
		in.silenceSamples = make([]int16, len(samples))
	}
	return in.silenceBuf[:len(data)], in.silenceSamples[:len(samples)]
}

func (in *callIngester) handleControlMessage(ctx context.Context, data []byte) bool {
	var m struct {
		Type          string `json:"type"`
		Language      string `json:"language"`
		MicHz         int    `json:"mic_hz"`
		PlayHz        int    `json:"play_hz"`
		AEC           bool   `json:"aec"`
		NS            bool   `json:"ns"`
		AGC           bool   `json:"agc"`
		Resampler     string `json:"resampler"`
		GenID         uint64 `json:"gen_id"`
		PlayedSamples int64  `json:"played_samples"`
	}
	if json.Unmarshal(data, &m) != nil {
		return false
	}
	switch m.Type {
	case "hangup":
		return true
	case "playout_ack":
		in.sess.OnPlayoutAck(m.GenID, m.PlayedSamples)
	case "client_meta":
		in.log.LogAttrs(ctx, slog.LevelInfo, "client_meta",
			slog.Int("mic_hz", m.MicHz),
			slog.Int("play_hz", m.PlayHz),
			slog.Bool("aec", m.AEC),
			slog.Bool("ns", m.NS),
			slog.Bool("agc", m.AGC),
			slog.String("resampler", m.Resampler),
		)
	case "set_language":
		in.switchLanguage(ctx, strings.TrimSpace(m.Language))
	}
	return false
}

func (in *callIngester) switchLanguage(ctx context.Context, nextLang string) {
	if !isValidLanguage(nextLang) {
		in.c.sendJSON(map[string]string{"type": "error", "message": "invalid language: " + nextLang})
		return
	}
	if nextLang == in.curLang {
		in.c.sendJSON(map[string]string{"type": "language", "language": in.curLang})
		return
	}
	dialCtx, dialCancel := context.WithTimeout(ctx, 10*time.Second)
	nextASR, err := in.srv.openASR(dialCtx, nextLang)
	dialCancel()
	if err != nil {
		in.log.LogAttrs(ctx, slog.LevelWarn, "asr_language_switch_failed",
			slog.String("language", nextLang),
			slog.String("err", err.Error()),
		)
		in.c.sendJSON(map[string]string{"type": "error", "message": "failed to switch language: " + err.Error()})
		return
	}
	in.asr.Swap(nextASR)
	in.sess.SetLanguage(nextLang)
	in.curLang = nextLang
	in.log.LogAttrs(ctx, slog.LevelInfo, "language_switched", slog.String("language", in.curLang))
	in.c.sendJSON(map[string]string{"type": "language", "language": in.curLang})
}
