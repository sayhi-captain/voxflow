// Package live runs real calls over WebSocket: a browser streams 16 kHz mono
// PCM16 microphone audio in; the server runs VAD -> fixed-silence endpointing
// -> ASR/LLM/TTS and streams paced 20 ms PCM16 frames back, plus JSON control
// messages (transcripts, timeline events) for the test client's panel.
//
// Wire protocol (/ws):
//
//	client -> server  binary: PCM16LE mono 16 kHz, any packet size <= 64 KiB
//	                  text:   {"type":"hangup"}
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
	"log/slog"
	"net/http"
	"sync"
	"sync/atomic"
	"time"

	"github.com/sayhi-captain/voxflow/internal/arbiter"
	"github.com/sayhi-captain/voxflow/internal/audio"
	"github.com/sayhi-captain/voxflow/internal/clock"
	"github.com/sayhi-captain/voxflow/internal/experiment"
	"github.com/sayhi-captain/voxflow/internal/pacer"
	"github.com/sayhi-captain/voxflow/internal/provider"
	"github.com/sayhi-captain/voxflow/internal/session"
	"github.com/sayhi-captain/voxflow/internal/telemetry"
	"github.com/sayhi-captain/voxflow/internal/vad"
	"github.com/sayhi-captain/voxflow/internal/ws"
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

	// NewASR opens a recognizer for one call.
	NewASR func(ctx context.Context) (ASR, error)
	LLM    provider.LLM
	TTS    provider.StreamingTTS

	// Pacer is the shared egress pacer and PacerClock the clock it is run
	// with; the server only registers/removes calls on it.
	Pacer      *pacer.Pacer
	PacerClock clock.Clock

	MaxCalls int           // concurrent calls (default 2)
	MaxCall  time.Duration // hard limit per call (default 10 min)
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
	if cfg.Log == nil {
		cfg.Log = slog.Default()
	}
	return &Server{
		cfg: cfg, sem: make(chan struct{}, cfg.MaxCalls), log: cfg.Log,
		up: ws.Upgrader{CheckOrigin: cfg.CheckOrigin, MaxMessage: 64 << 10},
	}, nil
}

// ServeWS is the /ws handler. It blocks for the duration of the call.
func (s *Server) ServeWS(w http.ResponseWriter, r *http.Request) {
	if s.cfg.Token != "" &&
		subtle.ConstantTimeCompare([]byte(r.URL.Query().Get("token")), []byte(s.cfg.Token)) != 1 {
		http.Error(w, "unauthorized", http.StatusUnauthorized)
		return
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
	log := s.log.With("call", id)
	log.Info("call started", "remote", conn.RemoteAddr().String())
	start := time.Now()
	s.runCall(id, conn, log)
	log.Info("call ended", "duration", time.Since(start).Round(time.Millisecond).String())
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
		// Provider failures must be visible in the server log, not only in the
		// browser's event list.
		r.log.Warn("inference degraded", "component", e.Payload["component"], "error", e.Payload["error"], "turn", e.TurnID)
	}
	r.c.sendJSON(struct {
		Type  string          `json:"type"`
		Event telemetry.Event `json:"event"`
	}{"event", e})
}

func (s *Server) runCall(id uint32, conn *ws.Conn, log *slog.Logger) {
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

	asr, err := s.cfg.NewASR(ctx)
	if err != nil {
		log.Error("asr connect failed", "err", err)
		c.sendJSON(map[string]string{"type": "error", "message": "speech recognition unavailable: " + err.Error()})
		time.Sleep(200 * time.Millisecond) // let the writer flush the error
		cancel()
		wg.Wait()
		_ = conn.CloseWith(ws.CloseInternalFail, "asr unavailable")
		return
	}

	cfg := s.cfg.Experiment
	clk := clock.NewAnchored()
	frameBuf := make([]byte, 2*audio.Frame20ms)
	sess := session.New(session.Deps{
		ID: id, Clock: clk, Cfg: cfg,
		Policy:      arbiter.NewFixed(clock.MsToSamples(int64(cfg.Endpoint.FixedSilenceMs))),
		ASR:         asr,
		LLM:         s.cfg.LLM,
		STTS:        s.cfg.TTS,
		System:      s.cfg.System,
		RequireText: true,
		Rec:         recorder{c, log},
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
	// Open the TTS connection now: otherwise the first reply of the call pays
	// the TLS + WebSocket handshake (seen as ~1.8 s from first token to first
	// audio on the first real run, vs ~0.3 s once warm).
	warm := func(name string, v any) {
		w, ok := v.(interface{ Warm(context.Context) error })
		if !ok {
			return
		}
		go func() {
			wctx, wcancel := context.WithTimeout(ctx, 10*time.Second)
			defer wcancel()
			if err := w.Warm(wctx); err != nil {
				log.Warn(name+" warm-up failed (will connect on first use)", "err", err)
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

	c.sendJSON(map[string]any{"type": "ready", "sample_rate": audio.SampleRate, "frame_ms": 20})

	// Ingest loop.
	err = s.ingest(ctx, c, sess, asr, clk, cfg, log)

	// Teardown.
	s.cfg.Pacer.Remove(id)
	sess.Close()
	_ = asr.Close()
	<-asrDone
	cancel()
	wg.Wait()
	if err != nil {
		log.Info("call closed", "reason", err.Error())
	}
	if n := c.dropped.Load(); n > 0 {
		log.Warn("dropped outbound messages (slow client)", "count", n)
	}
	_ = conn.Close()
}

func (s *Server) ingest(ctx context.Context, c *call, sess *session.Session, asr ASR, clk *clock.Anchored,
	cfg experiment.Config, log *slog.Logger) error {

	eng := vad.NewEngine(
		vad.NewEnergyModel(cfg.VAD.EnergyCenterDB, cfg.VAD.EnergySlopeDB),
		vad.Config{PosThreshold: cfg.VAD.PosThreshold, NegThreshold: cfg.VAD.NegThreshold, MinSilenceMs: cfg.VAD.MinSilenceMs, MinSpeechMs: cfg.VAD.MinSpeechMs},
	)
	rf := audio.NewReframer(audio.VADBlock)
	ring := audio.NewRing(audio.RawRingSamples, 0) // raw branch (design 4.1 item 5)
	batch := make([]vad.Block, 1)
	var pts int64
	var samples []int16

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
			if err := asr.Push(data, pts); err != nil {
				log.Warn("asr write failed", "err", err)
				c.sendJSON(map[string]string{"type": "error", "message": "speech recognition connection lost"})
				return err
			}
			clk.Anchor(pts + int64(len(samples))) // stream time = end of this packet
			_ = rf.Push(pts, samples, onBlock)
			pts += int64(len(samples))
		case ws.OpText:
			var m struct {
				Type string `json:"type"`
			}
			if json.Unmarshal(data, &m) == nil && m.Type == "hangup" {
				return nil
			}
		}
	}
}
