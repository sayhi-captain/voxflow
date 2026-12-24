package session

import (
	"context"
	"log/slog"
	"strings"

	"github.com/sayhi-captain/voxflow/internal/arbiter"
	"github.com/sayhi-captain/voxflow/internal/clock"
	"github.com/sayhi-captain/voxflow/internal/provider"
	"github.com/sayhi-captain/voxflow/internal/state"
	"github.com/sayhi-captain/voxflow/internal/telemetry"
)

// PlayoutAction names a server-to-client playback control directive.
type PlayoutAction string

// PlayoutAction values sent to the transport layer during barge-in.
const (
	PlayoutDuck   PlayoutAction = "duck"
	PlayoutResume PlayoutAction = "resume"
	PlayoutFlush  PlayoutAction = "flush"
)

// PlayoutControl is emitted to the transport layer on barge-in state changes.
type PlayoutControl struct {
	Action    PlayoutAction `json:"action"`
	GenID     uint64        `json:"gen_id"`
	Gain      float64       `json:"gain,omitempty"`
	RampMs    int           `json:"ramp_ms,omitempty"`
	FadeOutMs int           `json:"fade_out_ms,omitempty"`
}

// minAudibleTruncateSamples skips writing assistant history when fewer than
// 200 ms (3,200 samples @ 16 kHz) of audio were played before interruption.
const minAudibleTruncateSamples = 3200

type bcDispatch struct {
	classifier provider.BackchannelClassifier
	ctx        context.Context
	req        provider.BackchannelRequest
	gen        uint64
	seq        uint64
}

func resolveBargeConfig(d Deps) arbiter.BargeConfig {
	cfg := d.BargeCfg
	if strings.TrimSpace(cfg.Strategy) == "" && strings.TrimSpace(d.Cfg.Barge.Strategy) != "" {
		cfg.Strategy = d.Cfg.Barge.Strategy
	}
	if cfg.OnsetGateMs <= 0 && d.Cfg.Barge.OnsetGateMs > 0 {
		cfg.OnsetGateMs = d.Cfg.Barge.OnsetGateMs
	}
	if cfg.DVerifyMs <= 0 && d.Cfg.Barge.DVerifyMs > 0 {
		cfg.DVerifyMs = d.Cfg.Barge.DVerifyMs
	}
	if cfg.DLongMs <= 0 && d.Cfg.Barge.DLongMs > 0 {
		cfg.DLongMs = d.Cfg.Barge.DLongMs
	}
	if cfg.FalseInterruptResumeMs <= 0 && d.Cfg.Barge.FalseInterruptResumeMs > 0 {
		cfg.FalseInterruptResumeMs = d.Cfg.Barge.FalseInterruptResumeMs
	}
	if cfg.BoundaryStartMs == 0 && d.Cfg.Barge.BoundaryStartMs > 0 {
		cfg.BoundaryStartMs = d.Cfg.Barge.BoundaryStartMs
	}
	if cfg.BoundaryEndMs == 0 && d.Cfg.Barge.BoundaryEndMs > 0 {
		cfg.BoundaryEndMs = d.Cfg.Barge.BoundaryEndMs
	}
	if cfg.AECWarmupMs == 0 && d.Cfg.Barge.AECWarmupMs > 0 {
		cfg.AECWarmupMs = d.Cfg.Barge.AECWarmupMs
	}
	if cfg.BCThreshold <= 0 && d.Cfg.Barge.BCThreshold > 0 {
		cfg.BCThreshold = d.Cfg.Barge.BCThreshold
	}
	if d.RequireText {
		cfg.RequireTextForDLong = true
	}
	return cfg
}

// IsBargeInEnabled reports whether full-duplex barge-in arbitration is active.
func (s *Session) IsBargeInEnabled() bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.barge != nil && s.barge.Enabled()
}

// OnMicBlock feeds raw microphone audio energy into the EchoGate.
func (s *Session) OnMicBlock(pcm []int16) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.closed || s.barge == nil || !s.barge.Enabled() {
		return
	}
	s.barge.OnMicBlock(pcm)
}

// OnPlayoutAck records client-reported played sample progress for genID.
func (s *Session) OnPlayoutAck(genID uint64, playedSamples int64) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.closed || !s.started || genID == 0 || playedSamples < 0 {
		return
	}
	if genID == s.gen && playedSamples > s.ackedSamples {
		s.ackedGen = genID
		s.ackedSamples = playedSamples
	}
	s.emit(telemetry.PlayoutAck, s.now(), genID, 0, map[string]any{
		"played_samples": playedSamples,
		"played_ms":      round1(clock.SamplesToMs(playedSamples)),
	})
}

// History returns a snapshot copy of the LLM conversation history.
func (s *Session) History() []provider.Message {
	s.mu.Lock()
	defer s.mu.Unlock()
	return append([]provider.Message(nil), s.hist...)
}

func (s *Session) notifyPlayoutControlLocked(ctrl PlayoutControl) {
	if s.d.OnPlayoutControl != nil {
		s.d.OnPlayoutControl(ctrl)
	}
}

func (s *Session) cancelBackchannelLocked() {
	if s.bcCancel != nil {
		s.bcCancel()
		s.bcCancel = nil
		s.bcSeq++
	}
}

func (s *Session) clearBargeTextLocked() {
	s.bargeFinals = s.bargeFinals[:0]
	s.bargeInterim = ""
	s.bargeLastFinalEnd = 0
}

func (s *Session) peekBargeTextLocked() string {
	parts := make([]string, 0, len(s.bargeFinals)+1)
	parts = append(parts, s.bargeFinals...)
	if s.bargeInterim != "" {
		parts = append(parts, s.bargeInterim)
	}
	return strings.TrimSpace(strings.Join(parts, " "))
}

func (s *Session) dispatchBackchannel(disp *bcDispatch) {
	if disp == nil || disp.classifier == nil {
		return
	}
	sink := func(res provider.BackchannelResult) {
		s.onBackchannelResult(disp.gen, disp.seq, res)
	}
	if err := disp.classifier.ClassifyBackchannel(disp.ctx, disp.req, sink); err != nil {
		sink(provider.BackchannelResult{Err: err})
	}
}

func (s *Session) onBackchannelResult(gen, seq uint64, res provider.BackchannelResult) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.closed {
		return
	}
	if !s.id.AcceptAgent(gen) || seq != s.bcSeq {
		s.emit(telemetry.StaleDropped, s.now(), gen, 0, map[string]any{"kind": "backchannel_classify"})
		return
	}
	now := s.now()
	if res.Err != nil {
		s.emit(telemetry.InferenceDegraded, now, gen, 0, map[string]any{
			"component": "backchannel_classifier",
			"error":     res.Err.Error(),
		})
	}
	if s.m.State() != state.InterruptPending {
		return
	}
	d := s.barge.OnBackchannelResult(res, true, now)
	_ = s.handleBargeDecisionLocked(d, now)
}

func (s *Session) handleBargeDecisionLocked(d arbiter.BargeDecision, now int64) *bcDispatch {
	if d.Action == arbiter.BargeNone {
		return nil
	}
	gen := s.gen
	switch d.Action {
	case arbiter.BargeEchoSuspected:
		s.emit(telemetry.EchoSuspected, now, gen, 0, map[string]any{"reason": d.Reason})
		return nil

	case arbiter.BargeEnterPending:
		if _, err := s.m.Apply(state.EchoCleanOnset); err != nil {
			return nil
		}
		s.bargeStartTs = d.OnsetTs
		if s.bargeStartTs <= 0 {
			s.bargeStartTs = now
		}
		cfg := s.barge.Config()
		s.emit(telemetry.InterruptPending, now, gen, clock.SamplesToMs(now-s.bargeStartTs), map[string]any{
			"reason":   d.Reason,
			"onset_ts": s.bargeStartTs,
		})
		s.notifyPlayoutControlLocked(PlayoutControl{
			Action: PlayoutDuck,
			GenID:  gen,
			Gain:   cfg.DuckGain,
			RampMs: cfg.DuckRampMs,
		})
		return nil

	case arbiter.BargeClassify:
		if s.m.State() != state.InterruptPending {
			return nil
		}
		if s.d.Backchannel == nil {
			// Local zero-latency bilingual fallback when no external worker is attached.
			res := arbiter.ClassifyLocal(d.Text, d.SpeechMs)
			next := s.barge.OnBackchannelResult(res, true, now)
			return s.handleBargeDecisionLocked(next, now)
		}
		s.cancelBackchannelLocked()
		s.bcSeq++
		ctx, cancel := context.WithCancel(s.ctx)
		s.bcCancel = cancel
		return &bcDispatch{
			classifier: s.d.Backchannel,
			ctx:        ctx,
			gen:        gen,
			seq:        s.bcSeq,
			req: provider.BackchannelRequest{
				Tags:      state.Tags{Session: s.d.ID, TurnID: s.id.Turn(), GenID: gen},
				Text:      d.Text,
				AgentText: strings.TrimSpace(s.reply.String()),
				SpeechMs:  d.SpeechMs,
				Language:  s.effectiveLanguageLocked(),
			},
		}

	case arbiter.BargeResume:
		s.resumeFromPendingLocked(now, d)
		return nil

	case arbiter.BargeInterrupt:
		if s.m.State() == state.Speaking {
			if _, err := s.m.Apply(state.EchoCleanOnset); err != nil {
				return nil
			}
			s.bargeStartTs = d.OnsetTs
			if s.bargeStartTs <= 0 {
				s.bargeStartTs = now
			}
			s.emit(telemetry.InterruptPending, now, gen, clock.SamplesToMs(now-s.bargeStartTs), map[string]any{
				"reason":   d.Reason,
				"onset_ts": s.bargeStartTs,
			})
		}
		s.interruptLocked(now, d)
		return nil
	}
	return nil
}

func (s *Session) resumeFromPendingLocked(now int64, d arbiter.BargeDecision) {
	if _, err := s.m.Apply(state.ResolvedResume); err != nil {
		return
	}
	gen := s.gen
	pendingPeakDB := s.barge.PendingPeakDB()
	s.cancelBackchannelLocked()
	s.barge.ResetPending()
	if s.adaptive != nil {
		adj, ok := s.adaptive.OnBargeResume()
		s.applyAdaptiveLocked(adj, ok)
	}
	s.clearBargeTextLocked()
	s.bargeStartTs = 0
	cfg := s.barge.Config()
	payload := map[string]any{
		"reason":    d.Reason,
		"speech_ms": d.SpeechMs,
	}
	if d.Text != "" {
		payload["text"] = d.Text
	}
	if d.Confidence > 0 {
		payload["confidence"] = d.Confidence
	}
	if d.IntentLabel != "" {
		payload["intent_label"] = d.IntentLabel
	}
	if d.InferMs > 0 {
		payload["bc_infer_ms"] = d.InferMs
	}
	s.emit(telemetry.BackchannelFiltered, now, gen, float64(d.InferMs), payload)
	s.notifyPlayoutControlLocked(PlayoutControl{
		Action: PlayoutResume,
		GenID:  gen,
		RampMs: cfg.DuckRampMs,
	})
	if s.d.Log != nil {
		attrs := []slog.Attr{
			slog.Uint64("gen", gen),
			slog.String("reason", d.Reason),
			slog.String("text", d.Text),
			slog.Uint64("speech_ms", uint64(d.SpeechMs)),
		}
		if d.Reason == "no_text_timeout" || d.Reason == "false_interrupt_timeout" || d.Reason == "low_energy_timeout" {
			micDB, refDB, effFloorDB := s.barge.EchoDebugStats()
			attrs = append(attrs,
				slog.Float64("mic_db", round1(micDB)),
				slog.Float64("ref_db", round1(refDB)),
				slog.Float64("eff_floor_db", round1(effFloorDB)),
				slog.Float64("pending_peak_db", round1(pendingPeakDB)),
			)
		}
		s.d.Log.LogAttrs(s.ctx, slog.LevelInfo, "barge_in_resumed", attrs...)
	}
}

func (s *Session) interruptLocked(now int64, d arbiter.BargeDecision) {
	if _, err := s.m.Apply(state.ResolvedInterrupt); err != nil {
		return
	}
	gen := s.gen
	glog := s.genLog
	gctx := s.genCtx
	onsetTs := d.OnsetTs
	if onsetTs <= 0 {
		onsetTs = s.bargeStartTs
	}
	if onsetTs <= 0 {
		onsetTs = now
	}
	detectMs := clock.SamplesToMs(now - onsetTs)
	if detectMs < 0 {
		detectMs = 0
	}

	playedSamples := s.estimatePlayedSamplesLocked(gen, now)
	truncated := s.commitTruncatedReplyLocked(playedSamples)
	s.appendSideEffectAuditsLocked(false)
	s.logTurnSummaryLocked(truncated, true)

	s.cancelledCount++
	s.cancelPrefetchLocked()
	s.cancelBackchannelLocked()
	s.stopFillerTimerLocked()
	if s.route != nil {
		s.route.Stop()
	}
	if s.done != nil {
		s.done.Stop()
	}
	if s.genCancel != nil {
		s.genCancel()
	}
	s.id.CancelGen(gen)
	s.barge.OnAgentEnd()
	if s.adaptive != nil {
		adj, ok := s.adaptive.OnBargeInterrupt(d.Reason, d.Text)
		s.applyAdaptiveLocked(adj, ok)
	}
	s.resetGenLocked()
	s.userText = ""
	s.bargeStartTs = 0

	s.notifyPlayoutControlLocked(PlayoutControl{
		Action:    PlayoutFlush,
		GenID:     gen,
		FadeOutMs: s.fadeOutMs,
	})

	intPayload := map[string]any{
		"reason":          d.Reason,
		"barge_detect_ms": round1(detectMs),
		"played_samples":  playedSamples,
		"played_ms":       round1(clock.SamplesToMs(playedSamples)),
	}
	if truncated != "" {
		intPayload["truncated_text"] = truncated
	}
	if d.Text != "" {
		intPayload["text"] = d.Text
	}
	if d.InferMs > 0 {
		intPayload["bc_infer_ms"] = d.InferMs
	}
	s.emit(telemetry.UserInterrupted, now, gen, detectMs, intPayload)
	s.emit(telemetry.TTSCancelled, now, gen, detectMs, map[string]any{
		"reason":       "user_barge_in",
		"barge_reason": d.Reason,
	})
	if glog != nil {
		glog.LogAttrs(gctx, slog.LevelInfo, "user_interrupted",
			slog.String("reason", d.Reason),
			slog.String("text", d.Text),
			slog.Float64("barge_detect_ms", round1(detectMs)),
			slog.Int64("played_samples", playedSamples),
			slog.String("truncated_text", truncated),
		)
	}

	// Open the next user turn and promote any overlap transcript so the user's
	// opening words are never lost.
	s.promoteOverlapToNextTurnLocked(now, onsetTs)
}

func (s *Session) promoteOverlapToNextTurnLocked(now, onsetTs int64) {
	s.id.NextTurn()
	s.turnOpenedAt = now
	s.echoGuardUntil = 0
	s.finals = append(s.finals[:0], s.bargeFinals...)
	s.interim = s.bargeInterim
	s.lastFinalEndSamples = s.bargeLastFinalEnd
	s.carry = ""
	if s.userSpeaking {
		// User is still actively speaking after taking the floor: arm the
		// Audio-Text freshness barrier so pre-interruption text alone cannot
		// trigger an early commit before trailing ASR arrives.
		s.speechStartNormText = normalizePrefetchText(s.peekUserTextLocked())
	} else {
		s.speechStartNormText = ""
	}
	s.clearBargeTextLocked()
	s.spokeThisTurn = true
	s.silenceTimeouts = 0
	s.updatePolicyTextLocked()

	if s.userSpeaking {
		s.pendingEnd = false
		if onsetTs <= 0 {
			onsetTs = now
		}
		s.d.Policy.OnSpeechStart(onsetTs)
	} else {
		// User already finished a short utterance before transition: arm
		// endpointing from now so the new turn commits cleanly.
		s.pendingEnd = true
		s.endTs = now
		s.d.Policy.OnSpeechEnd(now)
	}
}
