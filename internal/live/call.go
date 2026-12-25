package live

import (
	"context"
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"errors"
	"log/slog"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/sayhi-captain/voxflow/internal/arbiter"
	"github.com/sayhi-captain/voxflow/internal/audio"
	"github.com/sayhi-captain/voxflow/internal/clock"
	"github.com/sayhi-captain/voxflow/internal/pacer"
	"github.com/sayhi-captain/voxflow/internal/provider"
	"github.com/sayhi-captain/voxflow/internal/session"
	"github.com/sayhi-captain/voxflow/internal/telemetry"
)

// call is the per-call runtime shared by every transport.
type call struct {
	srv   *Server
	id    uint32
	uuid  string
	tr    CallTransport
	start time.Time
	log   *slog.Logger

	ctx    context.Context
	cancel context.CancelFunc
	wg     sync.WaitGroup

	hangupCh     chan string
	hangupMu     sync.Mutex
	hangupReason string

	rec *callRecorder
}

func (c *call) sendJSON(v any) {
	if b, err := json.Marshal(v); err == nil {
		c.tr.SendJSON(b)
	}
}

type recorderItem struct {
	hasEvent bool
	ev       telemetry.Event
	rawMsg   any
}

// callRecorder forwards session telemetry and transcript frames to Prometheus,
// logs and the client off the session mutex via a single FIFO channel so JSON
// marshaling never extends the session critical section and transcript messages
// never overtake earlier ASRPartial/ASRFinal/TurnCommitted events.
type callRecorder struct {
	c       *call
	prom    *telemetry.PromRegistry
	ch      chan recorderItem
	done    chan struct{}
	dropped atomic.Uint64
	mu      sync.Mutex
	shut    bool
}

func newCallRecorder(c *call, prom *telemetry.PromRegistry) *callRecorder {
	r := &callRecorder{
		c:    c,
		prom: prom,
		ch:   make(chan recorderItem, 512),
		done: make(chan struct{}),
	}
	go r.run()
	return r
}

func (r *callRecorder) enqueue(item recorderItem) {
	r.mu.Lock()
	if r.shut {
		r.mu.Unlock()
		return
	}
	select {
	case r.ch <- item:
	default:
		r.dropped.Add(1)
	}
	r.mu.Unlock()
}

// Dropped returns the number of telemetry or transcript frames dropped because
// the 512-item recorder queue was full.
func (r *callRecorder) Dropped() uint64 {
	if r == nil {
		return 0
	}
	return r.dropped.Load()
}

func (r *callRecorder) Emit(e telemetry.Event) {
	// Keep transport generation tagging synchronous so subsequent audio frames
	// are tagged with the new gen_id before any async telemetry fan-out.
	if e.Type == telemetry.TTSFirstAudio && e.GenID > 0 {
		r.c.tr.OnNewGeneration(e.GenID)
	}
	r.enqueue(recorderItem{hasEvent: true, ev: e})
}

func (r *callRecorder) SendJSON(v any) {
	r.enqueue(recorderItem{rawMsg: v})
}

func (r *callRecorder) run() {
	defer close(r.done)
	for item := range r.ch {
		if !item.hasEvent {
			r.c.sendJSON(item.rawMsg)
			continue
		}
		e := item.ev
		if r.prom != nil {
			r.prom.ObserveEvent(e)
		}
		if e.Type == telemetry.InferenceDegraded {
			comp, _ := e.Payload["component"].(string)
			errMsg, _ := e.Payload["error"].(string)
			r.c.log.LogAttrs(r.c.ctx, slog.LevelWarn, "inference_degraded",
				slog.Uint64("turn", e.TurnID), slog.Uint64("gen", e.GenID),
				slog.String("component", comp), slog.String("err", errMsg))
		}
		r.c.sendJSON(struct {
			Type  string          `json:"type"`
			Event telemetry.Event `json:"event"`
		}{"event", e})
	}
}

func (r *callRecorder) Close() {
	r.mu.Lock()
	if r.shut {
		r.mu.Unlock()
		return
	}
	r.shut = true
	close(r.ch)
	r.mu.Unlock()
	<-r.done
}

func (s *Server) buildEndpointPolicy() (arbiter.Endpoint, error) {
	if s.cfg.NewEndpoint != nil {
		return s.cfg.NewEndpoint()
	}
	return arbiter.NewDynamic(
		clock.MsToSamples(int64(s.cfg.Experiment.Endpoint.FixedSilenceMs)),
		clock.MsToSamples(dynamicHesitationMs),
		clock.MsToSamples(dynamicTerminalMs),
	), nil
}

func newCallUUID() string {
	var b [16]byte
	_, _ = rand.Read(b[:])
	b[6] = (b[6] & 0x0f) | 0x40 // UUID v4
	b[8] = (b[8] & 0x3f) | 0x80 // RFC 4122 variant
	h := hex.EncodeToString(b[:])
	return h[0:8] + "-" + h[8:12] + "-" + h[12:16] + "-" + h[16:20] + "-" + h[20:]
}

// RunTransportCall executes one full-duplex call over tr: ASR / VAD / EOU /
// barge-in / LLM / TTS / pacer, identically for every transport. It blocks
// until the call ends and closes tr.
func (s *Server) RunTransportCall(parentCtx context.Context, tr CallTransport, initialLang string) {
	defer tr.Close()
	if s.cfg.Prom != nil {
		s.cfg.Prom.ActiveCalls.Inc()
		defer s.cfg.Prom.ActiveCalls.Dec()
	}
	id := s.nextID.Add(1)
	callUUID := newCallUUID()
	ctx, cancel := context.WithTimeout(parentCtx, s.cfg.MaxCall)
	s.callsMu.Lock()
	s.callCancels[id] = cancel
	s.callsMu.Unlock()
	defer func() {
		s.callsMu.Lock()
		delete(s.callCancels, id)
		s.callsMu.Unlock()
		cancel()
	}()
	c := &call{
		srv: s, id: id, uuid: callUUID, tr: tr, start: time.Now(), ctx: ctx, cancel: cancel,
		hangupCh: make(chan string, 1),
		log:      s.log.With(slog.String("call_id", callUUID), slog.String("transport", tr.TransportName())),
	}
	c.rec = newCallRecorder(c, s.cfg.Prom)
	defer c.rec.Close()
	caps := s.effectiveCapabilities()
	c.log.LogAttrs(ctx, slog.LevelInfo, "call_started", append([]slog.Attr{
		slog.String("remote", tr.RemoteAddr()),
		slog.String("language", initialLang),
	}, caps.LogAttrs()...)...)

	rawASR, err := s.openASR(ctx, initialLang)
	if err != nil {
		c.failEarly(ctx, "asr_unavailable", "speech recognition unavailable: "+err.Error(), "asr_connect_failed", err)
		return
	}
	asr := newSwitchableASR(rawASR)
	policy, err := s.buildEndpointPolicy()
	if err != nil {
		_ = asr.Close()
		c.failEarly(ctx, "endpoint_unavailable", "endpoint unavailable", "endpoint_strategy_failed", err)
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
	sess := c.newSession(clk, policy, asr, initialLang, rawAudio)
	sess.Start(nil)
	c.startAutoHangup()
	c.warmProvider(ctx, "tts", s.cfg.TTS, initialLang)
	c.warmProvider(ctx, "llm", s.cfg.LLM, "")
	s.cfg.Pacer.Add(id, s.cfg.PacerClock.Now(), func(pacer.Due) { sess.PumpFrame() })
	asrDone := startASRForwarder(asr, sess) //nolint:contextcheck // session manages per-generation contexts internally

	inHz, outHz := wireRatesOf(tr)
	c.sendJSON(s.readyMessage(c.uuid, tr, initialLang, inHz, outHz))

	ing := &callIngester{
		srv: s, send: c.sendJSON, sess: sess, asr: asr, rec: c.rec, curLang: initialLang,
		clk: clk, log: c.log, ring: ring, ringMu: &ringMu,
		asrRing: audio.NewRing(asrReplayMaxSamples, 0),
	}
	asr.SetOnDisconnect(func() {
		attrs := []slog.Attr{slog.String("language", ing.currentLang())}
		if err := asr.LastErr(); err != nil {
			attrs = append(attrs, slog.String("err", err.Error()))
		}
		c.log.LogAttrs(ctx, slog.LevelWarn, "asr_disconnected", attrs...)
		ing.triggerASRReconnect(ctx)
	})
	var ingestErr error
	if ingestErr = ing.initVAD(s.cfg.Experiment); ingestErr == nil {
		defer ing.closeVAD()
		ingestErr = tr.ReadLoop(ctx,
			func(samples []int16) error { return ing.feed(ctx, samples) },
			func(data []byte) bool { return ing.handleControl(ctx, data) },
		)
	}

	cancel()
	ing.waitASRReconnect()
	s.cfg.Pacer.Remove(id)
	_ = asr.Close()
	<-asrDone
	sess.Close()
	c.rec.Close()
	c.wg.Wait()
	c.logEnded(ctx, sess.Stats(), ingestErr)
}

func (s *Server) effectiveCapabilities() session.Capabilities {
	caps := s.cfg.Capabilities
	if ac, ok := s.cfg.TTS.(interface{ ActiveCap() string }); ok {
		if liveCap := ac.ActiveCap(); liveCap != "" {
			caps.TTS = liveCap
		}
	}
	return caps
}

func (s *Server) readyMessage(callID string, tr CallTransport, lang string, inHz, outHz int) map[string]any {
	ep := s.cfg.Experiment.Endpoint
	caps := s.effectiveCapabilities()
	return map[string]any{
		"type":        "ready",
		"call_id":     callID,
		"sample_rate": outHz,
		"in_hz":       inHz,
		"frame_ms":    20,
		"language":    lang,
		"transport":   tr.TransportName(),
		"capabilities": map[string]any{
			"vad": caps.VAD, "endpoint": caps.Endpoint, "barge_in": caps.BargeIn,
			"transport": tr.TransportName(),
			"asr":       caps.ASR, "llm": caps.LLM, "tts": caps.TTS,
			"t_trigger_ms": ep.TTriggerMs, "fixed_ms": ep.FixedSilenceMs,
			"w_min_ms": ep.WMinMs, "w_max_ms": ep.WMaxMs, "w_max_digit_ms": ep.WMaxDigitMs,
			"p_hi": ep.PHi, "p_lo": ep.PLo,
		},
	}
}

// failEarly reports a pre-session failure to the client and ends the call.
func (c *call) failEarly(ctx context.Context, closeReason, clientMsg, logEvent string, err error) {
	c.log.LogAttrs(ctx, slog.LevelError, "call_init_failed", slog.String("stage", logEvent), slog.String("err", err.Error()))
	c.sendJSON(map[string]string{"type": "error", "message": clientMsg})
	t := time.NewTimer(200 * time.Millisecond) // let the error message flush
	select {
	case <-t.C:
	case <-ctx.Done():
	}
	t.Stop()
	c.cancel()
	c.wg.Wait()
	c.log.LogAttrs(context.WithoutCancel(ctx), slog.LevelInfo, "call_ended",
		slog.String("hangup_reason", ""), slog.String("close_reason", closeReason),
		slog.Int64("duration_ms", time.Since(c.start).Milliseconds()),
		slog.Uint64("turns_answered", 0), slog.Uint64("cancelled", 0), slog.Uint64("discarded_empty", 0))
}

func (c *call) newSession(clk *clock.Anchored, policy arbiter.Endpoint, asr *switchableASR, initialLang string, rawAudio func(int) []int16) *session.Session {
	s := c.srv
	sessionLang := ""
	if s.cfg.NewASRWithLang != nil {
		sessionLang = initialLang
	}
	return session.New(session.Deps{
		ID: c.id, CallUUID: c.uuid, Clock: clk, Cfg: s.cfg.Experiment, Policy: policy, ASR: asr,
		Predictor: s.cfg.Predictor, Backchannel: s.cfg.Backchannel, BargeCfg: s.cfg.BargeCfg,
		RawAudio: rawAudio, LLM: s.cfg.LLM, STTS: s.cfg.TTS,
		Log: c.log, Caps: s.effectiveCapabilities(), System: s.cfg.System, Language: sessionLang,
		RequireText:             true,
		MaxSilenceTimeouts:      s.cfg.MaxSilenceTimeouts,
		MaxHistory:              s.cfg.MaxHistory,
		PostPlaybackEchoGuardMs: s.cfg.PostPlaybackEchoGuardMs,
		ChunkerCfg:              s.cfg.ChunkerCfg,
		EnablePrefetch:          s.cfg.EnablePrefetch,
		Fillers:                 s.cfg.Fillers,
		FillerDelayMs:           s.cfg.FillerDelayMs,
		Tools:                   s.cfg.Tools,
		ToolExecutor:            s.cfg.ToolExecutor,
		MaxToolRounds:           s.cfg.MaxToolRounds,
		ToolTimeout:             s.cfg.ToolTimeout,
		OnHangup: func(reason string) {
			select {
			case c.hangupCh <- reason:
			default:
			}
		},
		Rec: c.rec,
		OnText: func(role, text string) {
			c.rec.SendJSON(map[string]string{"type": "transcript", "role": role, "text": text})
		},
		OnTextDelta: func(role, delta string) {
			c.rec.SendJSON(map[string]string{"type": "transcript_delta", "role": role, "text": delta})
		},
		OnPlayoutControl: func(ctrl session.PlayoutControl) {
			c.tr.OnPlayoutControl(ctrl)
			msg := map[string]any{"type": "playout_control", "action": ctrl.Action, "gen_id": ctrl.GenID}
			if ctrl.Gain > 0 {
				msg["gain"] = ctrl.Gain
			}
			if ctrl.RampMs > 0 {
				msg["ramp_ms"] = ctrl.RampMs
			}
			if ctrl.FadeOutMs > 0 {
				msg["fade_out_ms"] = ctrl.FadeOutMs
			}
			c.sendJSON(msg)
		},
		Out: c.tr.SendAudio,
	})
}

// startAutoHangup handles automatic hangup initiated by the session (farewell
// complete or repeated silence timeout): notify the client, let queued farewell
// audio finish draining, then cancel ctx so ingest exits cleanly.
func (c *call) startAutoHangup() {
	c.wg.Add(1)
	go func() {
		defer c.wg.Done()
		select {
		case reason := <-c.hangupCh:
			c.hangupMu.Lock()
			c.hangupReason = reason
			c.hangupMu.Unlock()
			c.log.LogAttrs(c.ctx, slog.LevelInfo, "auto_hangup", slog.String("hangup_reason", reason))
			c.sendJSON(map[string]string{"type": "call_end", "reason": reason})
			delay := c.srv.cfg.OtherHangupDrain
			if reason == "agent_hangup" {
				delay = c.srv.cfg.AgentHangupDrain
			}
			timer := time.NewTimer(delay)
			defer timer.Stop()
			select {
			case <-timer.C:
			case <-c.ctx.Done():
			}
			c.cancel()
		case <-c.ctx.Done():
		}
	}()
}

func parseWarmLangs(spec string) []string {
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

// warmProvider opens TTS/LLM connections early so the first reply skips handshake latency.
func (c *call) warmProvider(ctx context.Context, name string, v any, langSpec string) {
	langs := parseWarmLangs(langSpec)
	wl, hasLangWarm := v.(interface {
		WarmLanguages(context.Context, []string) error
	})
	w, hasWarm := v.(interface{ Warm(context.Context) error })
	if (len(langs) == 0 || !hasLangWarm) && !hasWarm {
		return
	}
	c.wg.Add(1)
	go func() {
		defer c.wg.Done()
		wctx, wcancel := context.WithTimeout(ctx, 10*time.Second)
		defer wcancel()
		var err error
		if len(langs) > 0 && hasLangWarm {
			err = wl.WarmLanguages(wctx, langs)
		} else {
			err = w.Warm(wctx)
		}
		if err != nil && !errors.Is(err, context.Canceled) {
			c.log.LogAttrs(wctx, slog.LevelWarn, "provider_warmup_failed",
				slog.String("component", name), slog.String("err", err.Error()))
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

func (c *call) logEnded(ctx context.Context, stats session.Stats, ingestErr error) {
	c.hangupMu.Lock()
	hReason := c.hangupReason
	c.hangupMu.Unlock()
	closeReason := "hangup"
	if ingestErr != nil {
		if hReason != "" && errors.Is(ingestErr, context.Canceled) {
			closeReason = hReason
		} else {
			closeReason = ingestErr.Error()
		}
	}
	logCtx := context.WithoutCancel(ctx)
	if d, ok := c.tr.(interface{ Dropped() uint64 }); ok && d.Dropped() > 0 {
		c.log.LogAttrs(logCtx, slog.LevelWarn, "outbound_messages_dropped", slog.Uint64("count", d.Dropped()))
	}
	if dropped := c.rec.Dropped(); dropped > 0 {
		c.log.LogAttrs(logCtx, slog.LevelWarn, "recorder_events_dropped", slog.Uint64("count", dropped))
	}
	c.log.LogAttrs(logCtx, slog.LevelInfo, "call_ended", append(c.srv.cfg.Capabilities.StrategyAttrs(),
		slog.String("hangup_reason", hReason), slog.String("close_reason", closeReason),
		slog.Int64("duration_ms", time.Since(c.start).Milliseconds()),
		slog.Uint64("turns_answered", stats.TurnsAnswered),
		slog.Uint64("cancelled", stats.Cancelled),
		slog.Uint64("discarded_empty", stats.DiscardedEmpty),
	)...)
}

var _ provider.StreamingASR = (*switchableASR)(nil)
