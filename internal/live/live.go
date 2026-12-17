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
//	                          {"type":"hangup"}
//	server -> client  text:   {"type":"ready","sample_rate":16000,"frame_ms":20}
//	                          {"type":"transcript","role":"user|agent","text":"..."}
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
	// Capabilities records active capability identifiers for structured call logs.
	Capabilities session.Capabilities
	// ChunkerCfg configures streaming TTS sentence chunking (zero = defaults).
	ChunkerCfg chunker.Config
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
	startAttrs := []slog.Attr{
		slog.String("remote", conn.RemoteAddr().String()),
		slog.String("language", lang),
	}
	if s.cfg.Capabilities.VAD != "" {
		startAttrs = append(startAttrs, slog.String("vad_strategy", s.cfg.Capabilities.VAD))
	}
	if s.cfg.Capabilities.Endpoint != "" {
		startAttrs = append(startAttrs, slog.String("endpoint_strategy", s.cfg.Capabilities.Endpoint))
	}
	if s.cfg.Capabilities.BargeIn != "" {
		startAttrs = append(startAttrs, slog.String("barge_in_strategy", s.cfg.Capabilities.BargeIn))
	}
	if s.cfg.Capabilities.Intent != "" {
		startAttrs = append(startAttrs, slog.String("intent_strategy", s.cfg.Capabilities.Intent))
	}
	if s.cfg.Capabilities.ASR != "" {
		startAttrs = append(startAttrs, slog.String("asr_cap", s.cfg.Capabilities.ASR))
	}
	if s.cfg.Capabilities.LLM != "" {
		startAttrs = append(startAttrs, slog.String("llm_cap", s.cfg.Capabilities.LLM))
	}
	if s.cfg.Capabilities.TTS != "" {
		startAttrs = append(startAttrs, slog.String("tts_cap", s.cfg.Capabilities.TTS))
	}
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

func (s *Server) runCall(id uint32, conn *ws.Conn, initialLang string, log *slog.Logger) {
	start := time.Now()
	ctx, cancel := context.WithTimeout(context.Background(), s.cfg.MaxCall)
	defer cancel()

	c := &call{conn: conn, out: make(chan outbound, 512)}
	var wg sync.WaitGroup

	// Single writer.
	wg.Add(1)
	go func() {
		defer wg.Done()
		for {
			select {
			case m := <-c.out:
				var err error
				if m.binary {
					err = conn.WriteBinary(m.data)
				} else {
					err = conn.WriteText(string(m.data))
				}
				if err != nil {
					cancel()
					return
				}
			case <-ctx.Done():
				return
			}
		}
	}()

	rawASR, err := s.openASR(ctx, initialLang)
	if err != nil {
		log.LogAttrs(ctx, slog.LevelError, "asr_connect_failed", slog.String("err", err.Error()))
		c.sendJSON(map[string]string{"type": "error", "message": "speech recognition unavailable: " + err.Error()})
		flushTimer := time.NewTimer(200 * time.Millisecond)
		select {
		case <-flushTimer.C:
		case <-ctx.Done():
		}
		flushTimer.Stop()
		cancel()
		wg.Wait()
		_ = conn.CloseWith(ws.CloseInternalFail, "asr unavailable")
		log.LogAttrs(context.Background(), slog.LevelInfo, "call_ended",
			slog.String("hangup_reason", ""),
			slog.String("close_reason", "asr_unavailable"),
			slog.Int64("duration_ms", time.Since(start).Milliseconds()),
			slog.Uint64("turns_answered", 0),
			slog.Uint64("cancelled", 0),
			slog.Uint64("discarded_empty", 0),
		)
		return
	}
	asr := newSwitchableASR(rawASR)

	cfg := s.cfg.Experiment
	clk := clock.NewAnchored()
	frameBuf := make([]byte, 2*audio.Frame20ms)
	hangupCh := make(chan string, 1)
	var hangupMu sync.Mutex
	var hangupReason string

	sessionLang := ""
	if s.cfg.NewASRWithLang != nil {
		sessionLang = initialLang
	}
	var policy arbiter.Endpoint
	if s.cfg.NewEndpoint != nil {
		var epErr error
		policy, epErr = s.cfg.NewEndpoint()
		if epErr != nil {
			log.LogAttrs(ctx, slog.LevelError, "endpoint_strategy_failed", slog.String("err", epErr.Error()))
			_ = asr.Close()
			cancel()
			wg.Wait()
			_ = conn.CloseWith(ws.CloseInternalFail, "endpoint unavailable")
			return
		}
	} else {
		policy = arbiter.NewDynamic(
			clock.MsToSamples(int64(cfg.Endpoint.FixedSilenceMs)),
			clock.MsToSamples(dynamicHesitationMs),
			clock.MsToSamples(dynamicTerminalMs),
		)
	}
	sess := session.New(session.Deps{
		ID:                      id,
		Clock:                   clk,
		Cfg:                     cfg,
		Policy:                  policy,
		ASR:                     asr,
		LLM:                     s.cfg.LLM,
		STTS:                    s.cfg.TTS,
		Log:                     log,
		Caps:                    s.cfg.Capabilities,
		System:                  s.cfg.System,
		Language:                sessionLang,
		RequireText:             true,
		MaxSilenceTimeouts:      s.cfg.MaxSilenceTimeouts,
		MaxHistory:              s.cfg.MaxHistory,
		PostPlaybackEchoGuardMs: s.cfg.PostPlaybackEchoGuardMs,
		ChunkerCfg:              s.cfg.ChunkerCfg,
		OnHangup: func(reason string) {
			select {
			case hangupCh <- reason:
			default:
			}
		},
		Rec: recorder{c, log},
		OnText: func(role, text string) {
			c.sendJSON(map[string]string{"type": "transcript", "role": role, "text": text})
		},
		Out: func(frame []int16) {
			// Called from the pacer goroutine: copy and enqueue, never block.
			b := make([]byte, len(frameBuf))
			for i, v := range frame {
				binary.LittleEndian.PutUint16(b[2*i:], uint16(v))
			}
			select {
			case c.out <- outbound{binary: true, data: b}:
			default:
				c.dropped.Add(1)
			}
		},
	})
	sess.Start(nil)

	// Handle automatic hangup initiated by the session (farewell complete or
	// repeated silence timeout): notify the client, let queued farewell audio
	// finish draining, then cancel ctx so ingest exits cleanly.
	wg.Add(1)
	go func() {
		defer wg.Done()
		select {
		case reason := <-hangupCh:
			hangupMu.Lock()
			hangupReason = reason
			hangupMu.Unlock()
			log.LogAttrs(ctx, slog.LevelInfo, "auto_hangup", slog.String("hangup_reason", reason))
			c.sendJSON(map[string]string{"type": "call_end", "reason": reason})
			delay := s.cfg.OtherHangupDrain
			if reason == "agent_hangup" {
				delay = s.cfg.AgentHangupDrain
			}
			timer := time.NewTimer(delay)
			defer timer.Stop()
			select {
			case <-timer.C:
			case <-ctx.Done():
			}
			cancel()
		case <-ctx.Done():
		}
	}()

	// Open the TTS/LLM connections now so the first reply skips handshake latency.
	warm := func(name string, v any) {
		w, ok := v.(interface{ Warm(context.Context) error })
		if !ok {
			return
		}
		wg.Add(1)
		go func() {
			defer wg.Done()
			wctx, wcancel := context.WithTimeout(ctx, 10*time.Second)
			defer wcancel()
			if err := w.Warm(wctx); err != nil && !errors.Is(err, context.Canceled) {
				log.LogAttrs(wctx, slog.LevelWarn, "provider_warmup_failed",
					slog.String("component", name),
					slog.String("err", err.Error()),
				)
			}
		}()
	}
	warm("tts", s.cfg.TTS)
	warm("llm", s.cfg.LLM)
	s.cfg.Pacer.Add(id, s.cfg.PacerClock.Now(), func(pacer.Due) { sess.PumpFrame() })

	// ASR results -> session.
	asrDone := make(chan struct{})
	go func() {
		defer close(asrDone)
		for r := range asr.Results() {
			sess.OnASR(r)
		}
	}()

	c.sendJSON(map[string]any{"type": "ready", "sample_rate": audio.SampleRate, "frame_ms": 20, "language": initialLang})

	// Ingest loop.
	ingestErr := s.ingest(ctx, c, sess, asr, initialLang, clk, cfg, log)

	// Teardown.
	s.cfg.Pacer.Remove(id)
	sess.Close()
	_ = asr.Close()
	<-asrDone
	cancel()
	wg.Wait()

	hangupMu.Lock()
	hReason := hangupReason
	hangupMu.Unlock()
	closeReason := "hangup"
	if ingestErr != nil {
		if hReason != "" && errors.Is(ingestErr, context.Canceled) {
			closeReason = hReason
		} else {
			closeReason = ingestErr.Error()
		}
	}

	if n := c.dropped.Load(); n > 0 {
		log.LogAttrs(context.Background(), slog.LevelWarn, "outbound_messages_dropped", slog.Uint64("count", n))
	}
	stats := sess.Stats()
	endAttrs := make([]slog.Attr, 0, 10)
	if s.cfg.Capabilities.VAD != "" {
		endAttrs = append(endAttrs, slog.String("vad_strategy", s.cfg.Capabilities.VAD))
	}
	if s.cfg.Capabilities.Endpoint != "" {
		endAttrs = append(endAttrs, slog.String("endpoint_strategy", s.cfg.Capabilities.Endpoint))
	}
	if s.cfg.Capabilities.BargeIn != "" {
		endAttrs = append(endAttrs, slog.String("barge_in_strategy", s.cfg.Capabilities.BargeIn))
	}
	if s.cfg.Capabilities.Intent != "" {
		endAttrs = append(endAttrs, slog.String("intent_strategy", s.cfg.Capabilities.Intent))
	}
	endAttrs = append(endAttrs,
		slog.String("hangup_reason", hReason),
		slog.String("close_reason", closeReason),
		slog.Int64("duration_ms", time.Since(start).Milliseconds()),
		slog.Uint64("turns_answered", stats.TurnsAnswered),
		slog.Uint64("cancelled", stats.Cancelled),
		slog.Uint64("discarded_empty", stats.DiscardedEmpty),
	)
	log.LogAttrs(context.Background(), slog.LevelInfo, "call_ended", endAttrs...)
	_ = conn.Close()
}

func (s *Server) ingest(ctx context.Context, c *call, sess *session.Session, asr *switchableASR, curLang string, clk *clock.Anchored,
	cfg experiment.Config, log *slog.Logger) error {

	var vadModel vad.Model
	if s.cfg.NewVADModel != nil {
		var err error
		vadModel, err = s.cfg.NewVADModel()
		if err != nil {
			return err
		}
	} else {
		vadModel = vad.NewEnergyModel(cfg.VAD.EnergyCenterDB, cfg.VAD.EnergySlopeDB)
	}
	eng := vad.NewEngine(
		vadModel,
		vad.Config{PosThreshold: cfg.VAD.PosThreshold, NegThreshold: cfg.VAD.NegThreshold, MinSilenceMs: cfg.VAD.MinSilenceMs, MinSpeechMs: cfg.VAD.MinSpeechMs},
	)
	rf := audio.NewReframer(audio.VADBlock)
	ring := audio.NewRing(audio.RawRingSamples, 0) // raw branch (design 4.1 item 5)
	batch := make([]vad.Block, 1)
	var pts int64
	var samples []int16
	var silenceBuf []byte
	var silenceSamples []int16

	onBlock := func(blockPts int64, block []int16) {
		ring.Write(block)
		batch[0] = vad.Block{Session: 0, PtsSamples: blockPts, Samples: block}
		sess.OnVAD(eng.ProcessTick(batch)[0])
		sess.Tick()
	}

	// Unblock ReadMessage when the call's context ends (timeout or write failure).
	stop := context.AfterFunc(ctx, func() { _ = c.conn.SetReadDeadline(time.Unix(1, 0)) })
	defer stop()

	for {
		_ = c.conn.SetReadDeadline(time.Now().Add(15 * time.Second))
		op, data, err := c.conn.ReadMessage()
		if err != nil {
			if ctx.Err() != nil {
				return ctx.Err()
			}
			return err
		}
		switch op {
		case ws.OpBinary:
			if len(data) == 0 || len(data)%2 != 0 {
				continue
			}
			if cap(samples) < len(data)/2 {
				samples = make([]int16, len(data)/2)
			}
			samples = samples[:len(data)/2]
			for i := range samples {
				samples[i] = int16(binary.LittleEndian.Uint16(data[2*i:]))
			}
			asrData := data
			vadSamples := samples
			if sess.IsSpeaking() {
				// No barge-in yet: send silence to ASR and VAD while agent audio is
				// playing so speaker echo never buffers in Deepgram or spams VAD.
				if len(silenceBuf) < len(data) {
					silenceBuf = make([]byte, len(data))
				}
				asrData = silenceBuf[:len(data)]
				if len(silenceSamples) < len(samples) {
					silenceSamples = make([]int16, len(samples))
				}
				vadSamples = silenceSamples[:len(samples)]
			}
			if err := asr.Push(asrData, pts); err != nil {
				log.LogAttrs(ctx, slog.LevelWarn, "asr_write_failed", slog.String("err", err.Error()))
				c.sendJSON(map[string]string{"type": "error", "message": "speech recognition connection lost"})
				return err
			}
			clk.Anchor(pts + int64(len(samples))) // stream time = end of this packet
			_ = rf.Push(pts, vadSamples, onBlock)
			pts += int64(len(samples))
		case ws.OpText:
			var m struct {
				Type      string `json:"type"`
				Language  string `json:"language"`
				MicHz     int    `json:"mic_hz"`
				PlayHz    int    `json:"play_hz"`
				AEC       bool   `json:"aec"`
				NS        bool   `json:"ns"`
				AGC       bool   `json:"agc"`
				Resampler string `json:"resampler"`
			}
			if json.Unmarshal(data, &m) != nil {
				continue
			}
			switch m.Type {
			case "hangup":
				return nil
			case "client_meta":
				log.LogAttrs(ctx, slog.LevelInfo, "client_meta",
					slog.Int("mic_hz", m.MicHz),
					slog.Int("play_hz", m.PlayHz),
					slog.Bool("aec", m.AEC),
					slog.Bool("ns", m.NS),
					slog.Bool("agc", m.AGC),
					slog.String("resampler", m.Resampler),
				)
			case "set_language":
				nextLang := strings.TrimSpace(m.Language)
				if !isValidLanguage(nextLang) {
					c.sendJSON(map[string]string{"type": "error", "message": "invalid language: " + nextLang})
					continue
				}
				if nextLang == curLang {
					c.sendJSON(map[string]string{"type": "language", "language": curLang})
					continue
				}
				dialCtx, dialCancel := context.WithTimeout(ctx, 10*time.Second)
				nextASR, err := s.openASR(dialCtx, nextLang)
				dialCancel()
				if err != nil {
					log.LogAttrs(ctx, slog.LevelWarn, "asr_language_switch_failed",
						slog.String("language", nextLang),
						slog.String("err", err.Error()),
					)
					c.sendJSON(map[string]string{"type": "error", "message": "failed to switch language: " + err.Error()})
					continue
				}
				asr.Swap(nextASR)
				sess.SetLanguage(nextLang)
				curLang = nextLang
				log.LogAttrs(ctx, slog.LevelInfo, "language_switched", slog.String("language", curLang))
				c.sendJSON(map[string]string{"type": "language", "language": curLang})
			}
		}
	}
}
