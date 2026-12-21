package session

import (
	"log/slog"
	"strings"
	"time"

	"github.com/sayhi-captain/voxflow/internal/audio"
	"github.com/sayhi-captain/voxflow/internal/clock"
	"github.com/sayhi-captain/voxflow/internal/provider"
	"github.com/sayhi-captain/voxflow/internal/state"
	"github.com/sayhi-captain/voxflow/internal/telemetry"
)

// PumpFrame releases at most one 20 ms frame to Deps.Out. The shared pacer
// calls it every 20 ms for each live session; it also detects the end of the
// reply (stream finished and queue drained) and completes the turn.
func (s *Session) PumpFrame() {
	s.mu.Lock()
	if s.closed || s.d.Out == nil {
		s.mu.Unlock()
		return
	}
	st := s.m.State()
	if (st != state.Thinking && st != state.Speaking && st != state.InterruptPending) || s.gen == 0 || s.id.Live() != s.gen {
		s.mu.Unlock()
		return
	}
	gen := s.gen
	avail := len(s.pcm)

	if avail >= audio.Frame20ms || (s.ttsDone && avail > 0) {
		if !s.firstFrame && !s.onFirstAudioFrameLocked(gen) {
			s.mu.Unlock()
			return
		}
		var frame [audio.Frame20ms]int16
		n := copy(frame[:], s.pcm)
		s.pcm = s.pcm[n:]
		if len(s.pcm) == 0 {
			s.pcm = nil
		} else if cap(s.pcm) > 16384 && len(s.pcm)*4 < cap(s.pcm) {
			compacted := make([]int16, len(s.pcm))
			copy(compacted, s.pcm)
			s.pcm = compacted
		}
		s.sentSamples += int64(n)
		if s.barge != nil && s.barge.Enabled() {
			s.barge.OnAgentAudio(frame[:])
		}
		out := s.d.Out
		s.mu.Unlock()
		out(frame[:])
		return
	}
	if s.ttsDone && avail == 0 {
		if s.firstFrame {
			s.completeLocked(gen)
		} else {
			s.failGenLocked(gen, "tts", errNoAudio)
		}
	}
	s.mu.Unlock()
}

func (s *Session) onFirstAudioFrameLocked(gen uint64) bool {
	if _, err := s.m.Apply(state.FirstTTSFrame); err != nil {
		return false
	}
	s.firstFrame = true
	s.clearUserTextLocked() // anything transcribed so far is stale or echo
	s.clearBargeTextLocked()
	if !s.userSpeaking {
		s.pendingEnd = false // discard any noise blip that ended during Thinking
	}
	now := s.now()
	s.firstAudioTs = now
	if s.barge != nil {
		s.barge.OnAgentStart(now, true)
	}
	e2eMs := clock.SamplesToMs(now - s.speechEndTs)
	firstSentenceMs, ttsTTFBMs := s.ttsLatencyMsLocked(now)
	var s4GenMs, s5SynthMs float64
	if s.llmTs > 0 {
		s4GenMs = clock.SamplesToMs(s.llmTs - s.routeTs)
		s5SynthMs = clock.SamplesToMs(now - s.llmTs)
	}
	s.emit(telemetry.TTSFirstAudio, now, gen, e2eMs, map[string]any{
		"s1_endpoint_ms":       clock.SamplesToMs(s.commitTs - s.speechEndTs),
		"s2_text_ms":           0.0,
		"s3_route_ms":          clock.SamplesToMs(s.routeTs - s.commitTs),
		"s4_generate_ms":       s4GenMs,
		"s4_first_sentence_ms": firstSentenceMs,
		"s5_tts_ttfb_ms":       ttsTTFBMs,
		"s5_synth_ms":          s5SynthMs,
	})
	if s.genLog != nil {
		s.genLog.LogAttrs(s.genCtx, slog.LevelInfo, "tts_first_audio",
			slog.Float64("s5_tts_ttfb_ms", round1(ttsTTFBMs)),
			slog.Float64("e2e_ms", round1(e2eMs)),
		)
	}
	return true
}

func (s *Session) ttsLatencyMsLocked(audioTs int64) (firstSentenceMs, ttsTTFBMs float64) {
	if s.llmTs <= 0 {
		return 0.0, 0.0
	}
	if s.firstChunkSentTs > 0 {
		return clock.SamplesToMs(s.firstChunkSentTs - s.llmTs), clock.SamplesToMs(audioTs - s.firstChunkSentTs)
	}
	return 0.0, clock.SamplesToMs(audioTs - s.llmTs)
}

// ---- mock path -------------------------------------------------------------

func (s *Session) onTTS(gen uint64, a provider.TTSAudio) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.closed || !s.id.AcceptAgent(gen) || !a.First {
		return
	}
	if _, err := s.m.Apply(state.FirstTTSFrame); err != nil {
		return
	}
	now := s.now()
	s.firstAudioTs = now
	s.clearBargeTextLocked()
	if s.barge != nil {
		s.barge.OnAgentStart(now, true)
	}
	stages := map[string]any{
		"s1_endpoint_ms":       clock.SamplesToMs(s.commitTs - s.speechEndTs),
		"s2_text_ms":           0.0, // NullASR: transcript never gates the commit
		"s3_route_ms":          clock.SamplesToMs(s.routeTs - s.commitTs),
		"s4_generate_ms":       clock.SamplesToMs(s.llmTs - s.routeTs),
		"s4_first_sentence_ms": 0.0,
		"s5_tts_ttfb_ms":       clock.SamplesToMs(now - s.llmTs),
		"s5_synth_ms":          clock.SamplesToMs(now - s.llmTs),
	}
	s.emit(telemetry.TTSFirstAudio, now, gen, clock.SamplesToMs(now-s.speechEndTs), stages)
	dur := time.Duration(a.DurationMs) * time.Millisecond
	s.done = s.d.Clock.AfterFunc(dur, func() { s.onTTSDone(gen) })
}

func (s *Session) onTTSDone(gen uint64) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.closed || !s.id.AcceptAgent(gen) {
		return
	}
	s.completeLocked(gen)
}

// completeLocked ends a reply: records it in history and opens the next turn.
func (s *Session) completeLocked(gen uint64) {
	wasPending := s.m.State() == state.InterruptPending
	onsetTs := s.bargeStartTs
	if _, err := s.m.Apply(state.TTSCompleted); err != nil {
		return
	}
	now := s.now()
	endCall := s.endCallPending
	failedWithoutTTS := s.genFailed && !s.ttsAudioSeen
	if !failedWithoutTTS {
		s.turnsAnswered++
	}
	var ttsDonePayload map[string]any
	if endCall {
		ttsDonePayload = map[string]any{"end_call": true}
	}
	s.emit(telemetry.TTSCompleted, now, gen, 0, ttsDonePayload)
	reply := strings.TrimSpace(s.reply.String())
	if failedWithoutTTS {
		s.dropTurnHistoryLocked()
	} else if reply != "" {
		s.lastAgentText = reply
		s.hist = append(s.hist, provider.Message{Role: "assistant", Content: reply})
		s.notifyText("agent", reply)
	}
	s.logTurnSummaryLocked(reply, false)
	if s.adaptive != nil && !s.committedWithPendingASR {
		adj, ok := s.adaptive.OnCleanCommit()
		s.applyAdaptiveLocked(adj, ok)
	}
	s.cancelBackchannelLocked()
	if s.barge != nil {
		s.barge.OnAgentEnd()
	}
	s.bargeStartTs = 0
	s.id.CancelGen(gen)
	s.genCancel()
	s.resetGenLocked()
	s.userText = ""
	if endCall {
		s.clearBargeTextLocked()
		s.requestHangupLocked("agent_hangup")
		return
	}
	// If TTS finished while an echo-clean overlap utterance was already in
	// InterruptPending, promote the overlap transcript into the next user turn
	// instead of discarding it behind the post-playback echo guard.
	if wasPending && (s.userSpeaking || len(s.bargeFinals) > 0 || s.bargeInterim != "") {
		s.promoteOverlapToNextTurnLocked(now, onsetTs)
		return
	}
	s.clearBargeTextLocked()
	// Next user turn opens.
	s.id.NextTurn()
	s.turnOpenedAt = now
	if s.d.RequireText {
		// Clear any echo/noise speech state left over from playback so we don't
		// fire a phantom empty TurnEvaluated immediately after TTSCompleted.
		s.pendingEnd = false
		s.spokeThisTurn = false
		s.clearUserTextLocked()
		s.echoGuardUntil = now + s.echoGuardSamples
	} else {
		// Mock baseline keeps speech heard during agent playback carried over.
		s.spokeThisTurn = s.userSpeaking || s.pendingEnd
	}
}

func (s *Session) logTurnSummaryLocked(reply string, interrupted bool) {
	if s.genLog == nil || s.firstAudioTs <= 0 {
		return
	}
	firstSentenceMs, ttsTTFBMs := s.ttsLatencyMsLocked(s.firstAudioTs)
	var s4LLMTtftMs float64
	if s.llmTs > 0 {
		s4LLMTtftMs = clock.SamplesToMs(s.llmTs - s.routeTs)
	}
	caps := s.d.Caps
	if ac, ok := s.d.STTS.(interface{ ActiveCap() string }); ok {
		if liveCap := ac.ActiveCap(); liveCap != "" {
			caps.TTS = liveCap
		}
	}
	sumAttrs := append(caps.LogAttrs(),
		slog.Bool("interrupted", interrupted),
		slog.Float64("e2e_ms", round1(clock.SamplesToMs(s.firstAudioTs-s.speechEndTs))),
		slog.Float64("s1_endpoint_ms", round1(clock.SamplesToMs(s.commitTs-s.speechEndTs))),
		slog.Float64("s3_route_ms", round1(clock.SamplesToMs(s.routeTs-s.commitTs))),
		slog.Float64("s4_llm_ttft_ms", round1(s4LLMTtftMs)),
		slog.Float64("s4_first_sentence_ms", round1(firstSentenceMs)),
		slog.Float64("s5_tts_ttfb_ms", round1(ttsTTFBMs)),
		slog.Float64("llm_reasoning_ms", round1(s.llmReasoningMs)),
		slog.String("agent_text", reply),
	)
	if s.speculativeHit {
		sumAttrs = append(sumAttrs,
			slog.Bool("speculative_hit", true),
			slog.Float64("speculative_saved_ms", round1(s.speculativeSavedMs)),
		)
	}
	if s.fillerPlayed {
		sumAttrs = append(sumAttrs, slog.Bool("filler_played", true))
	}
	s.genLog.LogAttrs(s.genCtx, slog.LevelInfo, "turn_summary", sumAttrs...)
}

// lateContinuationLocked handles user speech after commit but before any
// agent audio: cancel the generation and reopen the SAME user turn, merging
// the committed text with whatever the user says next.
func (s *Session) lateContinuationLocked() {
	s.cancelPendingGenLocked("late_continuation", true, s.userText)
}

// latePartialFinalizationLocked handles a late-arriving ASRFinal during
// Thinking that expands an utterance committed with pending ASR. Unlike
// lateContinuationLocked, it does not inflate adaptive WMaxMs (this is ASR
// finalization RTT rather than user speech continuation) and restores only
// committedFinalPrefix so the incoming ASRFinal replaces rather than
// duplicates the superseded partial.
func (s *Session) latePartialFinalizationLocked() {
	s.cancelPendingGenLocked("late_partial_final", false, s.committedFinalPrefix)
}

func (s *Session) cancelPendingGenLocked(reason string, adapt bool, carryText string) {
	if _, err := s.m.Apply(state.LateContinuation); err != nil {
		return
	}
	if adapt && s.adaptive != nil {
		adj, ok := s.adaptive.OnLateContinuation()
		s.applyAdaptiveLocked(adj, ok)
	}
	gen := s.gen
	stage := s.genStage
	if stage == "" {
		stage = "llm_headers"
	}
	glog := s.genLog
	gctx := s.genCtx
	s.cancelledCount++
	s.cancelPrefetchLocked()
	s.stopFillerTimerLocked()
	if s.route != nil {
		s.route.Stop()
	}
	s.genCancel()
	s.id.CancelGen(gen)
	if s.userText != "" {
		s.dropTurnHistoryLocked()
		s.userText = ""
	}
	s.carry = carryText
	s.resetGenLocked()
	now := s.now()
	if !s.userSpeaking && s.pendingEnd {
		// Speech already ended while we were waiting in Thinking for ASR;
		// re-arm the silence window from now so ASR.Finalize has time to flush
		// before commit instead of committing immediately on a partial transcript.
		s.endTs = now
		s.d.Policy.OnSpeechEnd(now)
	}
	s.emit(telemetry.TTSCancelled, now, gen, 0, map[string]any{"reason": reason, "stage": stage})
	if glog != nil {
		glog.LogAttrs(gctx, slog.LevelWarn, "generation_cancelled",
			slog.String("reason", reason),
			slog.String("stage", stage),
		)
	}
}
