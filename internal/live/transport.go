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
	"time"

	"github.com/sayhi-captain/voxflow/internal/audio"
	"github.com/sayhi-captain/voxflow/internal/clock"
	"github.com/sayhi-captain/voxflow/internal/pacer"
	"github.com/sayhi-captain/voxflow/internal/session"
	"github.com/sayhi-captain/voxflow/internal/telemetry"
)

// CallTransport abstracts the bidirectional media & control channel for one
// live voice call (implemented by Pion WebRTC in internal/rtc).
type CallTransport interface {
	RemoteAddr() string
	TransportName() string
	// SendJSON enqueues a JSON control/transcript/event message without blocking.
	SendJSON(data []byte)
	// SendAudio enqueues one 20 ms 16 kHz mono PCM16 agent audio frame without blocking.
	SendAudio(frame []int16)
	// OnPlayoutControl applies transport-level duck/resume/flush controls.
	OnPlayoutControl(ctrl session.PlayoutControl)
	// OnNewGeneration notifies the transport when a new agent TTS generation starts.
	OnNewGeneration(genID uint64)
	// ReadLoop blocks until ctx is done, the peer disconnects, or onControl returns true.
	ReadLoop(ctx context.Context, onAudio func(pcm []int16) error, onControl func(data []byte) bool) error
	// Close closes the underlying transport connection.
	Close()
}

// AuthorizeRequest checks ?token= against Server's configured Token.
func (s *Server) AuthorizeRequest(r *http.Request) bool {
	if s.cfg.Token == "" {
		return true
	}
	return subtle.ConstantTimeCompare([]byte(r.URL.Query().Get("token")), []byte(s.cfg.Token)) == 1
}

// ResolveLanguage returns a validated language from ?lang= or DefaultLanguage.
func (s *Server) ResolveLanguage(r *http.Request) string {
	lang := strings.TrimSpace(r.URL.Query().Get("lang"))
	if !isValidLanguage(lang) {
		return s.cfg.DefaultLanguage
	}
	return lang
}

// TryAcquireCall reserves a concurrent call slot. The caller must invoke the
// returned release function exactly once when the call ends.
func (s *Server) TryAcquireCall() (release func(), ok bool) {
	select {
	case s.sem <- struct{}{}:
		var once sync.Once
		return func() { once.Do(func() { <-s.sem }) }, true
	default:
		return nil, false
	}
}

type transportRecorder struct {
	tr  CallTransport
	log *slog.Logger
}

func (r transportRecorder) Emit(e telemetry.Event) {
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
	if e.Type == telemetry.TTSFirstAudio && e.GenID > 0 {
		r.tr.OnNewGeneration(e.GenID)
	}
	b, err := json.Marshal(struct {
		Type  string          `json:"type"`
		Event telemetry.Event `json:"event"`
	}{"event", e})
	if err == nil {
		r.tr.SendJSON(b)
	}
}

func sendTransportJSON(tr CallTransport, v any) {
	b, err := json.Marshal(v)
	if err != nil {
		return
	}
	tr.SendJSON(b)
}

// RunTransportCall executes a full-duplex live call over an external
// CallTransport (such as Pion WebRTC), reusing the exact same ASR/VAD/EOU/
// Barge-in/LLM/TTS/Pacer pipeline as ServeWS.
func (s *Server) RunTransportCall(tr CallTransport, initialLang string) {
	defer tr.Close()

	id := s.nextID.Add(1)
	callLog := s.log.With(
		slog.Int64("call_id", int64(id)),
		slog.String("transport", tr.TransportName()),
	)
	startAttrs := append([]slog.Attr{
		slog.String("remote", tr.RemoteAddr()),
		slog.String("language", initialLang),
	}, s.cfg.Capabilities.LogAttrs()...)
	callLog.LogAttrs(context.Background(), slog.LevelInfo, "call_started", startAttrs...)

	ctx, cancel := context.WithTimeout(context.Background(), s.cfg.MaxCall)
	defer cancel()
	start := time.Now()

	rawASR, err := s.openASR(ctx, initialLang)
	if err != nil {
		callLog.LogAttrs(ctx, slog.LevelError, "asr_connect_failed", slog.String("err", err.Error()))
		sendTransportJSON(tr, map[string]string{"type": "error", "message": "speech recognition unavailable: " + err.Error()})
		time.Sleep(200 * time.Millisecond)
		callLog.LogAttrs(context.Background(), slog.LevelInfo, "call_ended",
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

	var policyBuildErr error
	policy := func() (p any) { return nil }
	_ = policy
	epPolicy, err := (&callRunner{srv: s}).buildEndpointPolicy()
	if err != nil {
		policyBuildErr = err
		callLog.LogAttrs(ctx, slog.LevelError, "endpoint_strategy_failed", slog.String("err", policyBuildErr.Error()))
		_ = asr.Close()
		return
	}

	ring := audio.NewRing(audio.RawRingSamples, 0)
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

	hangupCh := make(chan string, 1)
	var hangupMu sync.Mutex
	var hangupReason string

	clk := clock.NewAnchored()
	sessionLang := ""
	if s.cfg.NewASRWithLang != nil {
		sessionLang = initialLang
	}
	sess := session.New(session.Deps{
		ID:                      id,
		Clock:                   clk,
		Cfg:                     s.cfg.Experiment,
		Policy:                  epPolicy,
		ASR:                     asr,
		Predictor:               s.cfg.Predictor,
		Backchannel:             s.cfg.Backchannel,
		BargeCfg:                s.cfg.BargeCfg,
		RawAudio:                rawAudio,
		LLM:                     s.cfg.LLM,
		STTS:                    s.cfg.TTS,
		Log:                     callLog,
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
		Rec: transportRecorder{tr: tr, log: callLog},
		OnText: func(role, text string) {
			sendTransportJSON(tr, map[string]string{"type": "transcript", "role": role, "text": text})
		},
		OnTextDelta: func(role, delta string) {
			sendTransportJSON(tr, map[string]string{"type": "transcript_delta", "role": role, "text": delta})
		},
		OnPlayoutControl: func(ctrl session.PlayoutControl) {
			tr.OnPlayoutControl(ctrl)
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
			sendTransportJSON(tr, msg)
		},
		Out: func(frame []int16) {
			tr.SendAudio(frame)
		},
	})
	sess.Start(nil)

	var wg sync.WaitGroup
	wg.Add(1)
	go func() {
		defer wg.Done()
		select {
		case reason := <-hangupCh:
			hangupMu.Lock()
			hangupReason = reason
			hangupMu.Unlock()
			callLog.LogAttrs(ctx, slog.LevelInfo, "auto_hangup", slog.String("hangup_reason", reason))
			sendTransportJSON(tr, map[string]string{"type": "call_end", "reason": reason})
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
				callLog.LogAttrs(wctx, slog.LevelWarn, "provider_warmup_failed",
					slog.String("component", name),
					slog.String("err", err.Error()),
				)
			}
		}()
	}
	warm("tts", s.cfg.TTS)
	warm("llm", s.cfg.LLM)

	s.cfg.Pacer.Add(id, s.cfg.PacerClock.Now(), func(pacer.Due) { sess.PumpFrame() })
	asrDone := startASRForwarder(asr, sess)

	ep := s.cfg.Experiment.Endpoint
	sendTransportJSON(tr, map[string]any{
		"type":        "ready",
		"sample_rate": audio.SampleRate,
		"frame_ms":    20,
		"language":    initialLang,
		"transport":   tr.TransportName(),
		"capabilities": map[string]any{
			"vad":            s.cfg.Capabilities.VAD,
			"endpoint":       s.cfg.Capabilities.Endpoint,
			"barge_in":       s.cfg.Capabilities.BargeIn,
			"transport":      tr.TransportName(),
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
		sess:    sess,
		asr:     asr,
		curLang: initialLang,
		clk:     clk,
		log:     callLog,
		ring:    ring,
		ringMu:  &ringMu,
	}
	var pcmBytes []byte
	var ingestErr error
	if err := ing.initVAD(s.cfg.Experiment); err != nil {
		ingestErr = err
	} else {
		defer ing.closeVAD()
		ingestErr = tr.ReadLoop(ctx, func(samples []int16) error {
			if len(samples) == 0 {
				return nil
			}
			need := len(samples) * 2
			if cap(pcmBytes) < need {
				pcmBytes = make([]byte, need)
			}
			pcmBytes = pcmBytes[:need]
			for i, v := range samples {
				binary.LittleEndian.PutUint16(pcmBytes[2*i:], uint16(v))
			}
			asrData, vadSamples := ing.muteWhileSpeaking(pcmBytes, samples)
			if err := ing.asr.Push(asrData, ing.pts); err != nil {
				callLog.LogAttrs(ctx, slog.LevelWarn, "asr_write_failed", slog.String("err", err.Error()))
				sendTransportJSON(tr, map[string]string{"type": "error", "message": "speech recognition connection lost"})
				return err
			}
			ing.clk.Anchor(ing.pts + int64(len(samples)))
			_ = ing.rf.Push(ing.pts, vadSamples, ing.onBlock)
			ing.pts += int64(len(samples))
			return nil
		}, func(data []byte) bool {
			return ing.handleTransportControlMessage(ctx, tr, data)
		})
	}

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
	stats := sess.Stats()
	endAttrs := append(s.cfg.Capabilities.StrategyAttrs(),
		slog.String("hangup_reason", hReason),
		slog.String("close_reason", closeReason),
		slog.Int64("duration_ms", time.Since(start).Milliseconds()),
		slog.Uint64("turns_answered", stats.TurnsAnswered),
		slog.Uint64("cancelled", stats.Cancelled),
		slog.Uint64("discarded_empty", stats.DiscardedEmpty),
	)
	callLog.LogAttrs(context.Background(), slog.LevelInfo, "call_ended", endAttrs...)
}

func (in *callIngester) handleTransportControlMessage(ctx context.Context, tr CallTransport, data []byte) bool {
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
		nextLang := strings.TrimSpace(m.Language)
		if !isValidLanguage(nextLang) {
			sendTransportJSON(tr, map[string]string{"type": "error", "message": "invalid language: " + nextLang})
			return false
		}
		if nextLang == in.curLang {
			sendTransportJSON(tr, map[string]string{"type": "language", "language": in.curLang})
			return false
		}
		dialCtx, dialCancel := context.WithTimeout(ctx, 10*time.Second)
		nextASR, err := in.srv.openASR(dialCtx, nextLang)
		dialCancel()
		if err != nil {
			in.log.LogAttrs(ctx, slog.LevelWarn, "asr_language_switch_failed",
				slog.String("language", nextLang),
				slog.String("err", err.Error()),
			)
			sendTransportJSON(tr, map[string]string{"type": "error", "message": "failed to switch language: " + err.Error()})
			return false
		}
		in.asr.Swap(nextASR)
		in.sess.SetLanguage(nextLang)
		in.curLang = nextLang
		in.log.LogAttrs(ctx, slog.LevelInfo, "language_switched", slog.String("language", in.curLang))
		sendTransportJSON(tr, map[string]string{"type": "language", "language": in.curLang})
	}
	return false
}
