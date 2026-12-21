package session

import (
	"context"
	"log/slog"
	"strings"

	"github.com/sayhi-captain/voxflow/internal/arbiter"
	"github.com/sayhi-captain/voxflow/internal/chunker"
	"github.com/sayhi-captain/voxflow/internal/clock"
	"github.com/sayhi-captain/voxflow/internal/provider"
	"github.com/sayhi-captain/voxflow/internal/state"
	"github.com/sayhi-captain/voxflow/internal/telemetry"
)

func (s *Session) tickListeningLocked(now int64) bool {
	if s.userSpeaking {
		return false
	}
	if s.pendingEnd && now-s.endTs >= s.tTrigger {
		_, _ = s.m.Apply(state.SilenceTrigger)
		return true
	}
	if !s.pendingEnd && !s.spokeThisTurn && now-s.turnOpenedAt >= s.noSpeech {
		s.handleNoSpeechTimeoutLocked(now)
	}
	return false
}

func (s *Session) handleNoSpeechTimeoutLocked(now int64) {
	s.emit(telemetry.UserSilenceTimeout, now, 0, 0, nil)
	if !s.d.RequireText {
		sig, hasSig := s.policySignalsLocked()
		s.commitLocked(now, s.turnOpenedAt, "no_speech", state.NoSpeechTimeout, sig, hasSig)
		return
	}
	s.silenceTimeouts++
	if s.d.MaxSilenceTimeouts > 0 && s.silenceTimeouts >= s.d.MaxSilenceTimeouts {
		s.requestHangupLocked("silence_timeout")
		return
	}
	s.turnOpenedAt = now // live: nothing to answer; just re-arm the timeout
}

// ---- commit and generation -------------------------------------------------

func (s *Session) resetGenLocked() {
	s.chunk = chunker.New(s.chunkCfg)
	s.reply.Reset()
	s.markerBuf = ""
	s.endCallPending = false
	s.ttsIn = nil
	s.pcm = nil
	s.ttsDone = false
	s.firstFrame = false
	s.llmSeen = false
	s.speechInThinking = false
	s.firstChunkSentTs = 0
	s.firstAudioTs = 0
	s.llmReasoningMs = 0
	s.chunkIdx = 0
	s.genStage = ""
	s.genHistStart = -1
	s.genFailed = false
	s.toolRound = 0
	s.turnSideEffects = nil
	s.genLog = nil
	s.sentSamples = 0
	s.ackedGen = 0
	s.ackedSamples = 0
	s.wordSpans = nil
	s.speculativeHit = false
	s.speculativeSavedMs = 0
	s.fillerPlayed = false
	s.ttsAudioSeen = false
	s.committedWithPendingASR = false
	s.committedFinalPrefix = ""
	s.stopFillerTimerLocked()
}

// stripEndCallMarkerLocked removes EndCallMarker and any hallucinated
// InterruptedMarker from streamed LLM text while holding back only a trailing
// prefix that could still complete either marker.
func (s *Session) stripEndCallMarkerLocked(delta string, final bool) (string, bool) {
	buf := s.markerBuf + delta
	s.markerBuf = ""
	found := false
	for {
		idx := strings.Index(buf, EndCallMarker)
		if idx < 0 {
			break
		}
		found = true
		buf = buf[:idx] + buf[idx+len(EndCallMarker):]
	}
	for {
		idx := strings.Index(buf, InterruptedMarker)
		if idx < 0 {
			break
		}
		buf = buf[:idx] + buf[idx+len(InterruptedMarker):]
	}
	if !final {
		hold := 0
		for _, marker := range []string{EndCallMarker, InterruptedMarker} {
			maxCheck := len(marker) - 1
			if len(buf) < maxCheck {
				maxCheck = len(buf)
			}
			for n := maxCheck; n > hold; n-- {
				if strings.HasPrefix(marker, buf[len(buf)-n:]) {
					hold = n
					break
				}
			}
		}
		if hold > 0 {
			s.markerBuf = buf[len(buf)-hold:]
			buf = buf[:len(buf)-hold]
		}
	}
	return buf, found
}

// commitLocked closes the user turn and starts a committed generation.
// If a speculative LLM prefetch matched the committed text, it returns the
// adopted prefetchState so the caller can drain buffered chunks outside s.mu.
func (s *Session) commitLocked(now, speechEnd int64, reason string, trig state.Trigger, sig arbiter.SignalSnapshot, hasSig bool) *prefetchState {
	s.cancelPredictionLocked()
	s.partialGraceUntil = 0
	s.partialGraceSpeechEnd = 0
	hasPartial := s.interim != ""
	hasPendingASR := s.hasPendingASRLocked()
	finalPrefix := s.peekFinalPrefixLocked()
	text := s.peekUserTextLocked()
	if s.d.RequireText && text == "" && trig == state.CommitReady {
		s.discardEmptyTurnLocked(now)
		return nil
	}
	if _, err := s.m.Apply(trig); err != nil {
		s.cancelPrefetchLocked()
		return nil
	}
	s.clearUserTextLocked()
	s.userText = text
	histStart := len(s.hist)
	if text != "" {
		s.hist = append(s.hist, provider.Message{Role: "user", Content: text})
		s.notifyText("user", text)
	}
	s.resetGenLocked()
	s.genHistStart = histStart
	s.committedWithPendingASR = hasPendingASR
	s.committedFinalPrefix = finalPrefix
	s.speechEndTs = speechEnd
	s.commitTs = now
	s.gen = s.id.StartGen(false)
	gen := s.gen
	genCtx, genCancel := context.WithCancel(context.Background())
	s.genCtx = genCtx
	adoptPF, savedMs := s.tryAdoptPrefetchLocked(text, gen, now)
	if adoptPF != nil {
		s.genCancel = func() {
			genCancel()
			adoptPF.cancel()
		}
		s.speculativeHit = true
		s.speculativeSavedMs = savedMs
		s.routeTs = now
	} else {
		s.genCancel = genCancel
	}
	s.genStage = "llm_headers"
	if s.d.Log != nil {
		s.genLog = s.d.Log.With(slog.Uint64("turn", s.id.Turn()), slog.Uint64("gen", gen))
	}
	s1 := clock.SamplesToMs(now - speechEnd)
	commitPayload := map[string]any{
		"arm": s.d.Cfg.Endpoint.Arm, "reason": reason, "speech_end_ts": speechEnd,
	}
	if adoptPF != nil {
		commitPayload["speculative_hit"] = true
		commitPayload["speculative_saved_ms"] = round1(savedMs)
	}
	attachPolicySignals(commitPayload, sig, hasSig)
	s.emit(telemetry.TurnCommitted, now, gen, s1, commitPayload)
	s.logTurnCommittedLocked(now, reason, text, s1, hasPartial)
	s.armFillerTimerLocked(gen)
	if adoptPF == nil {
		s.route = s.d.Clock.AfterFunc(s.routeDur, func() { s.onRoute(gen) })
	}
	return adoptPF
}

func (s *Session) discardEmptyTurnLocked(now int64) {
	// Noise, or a transcript that never arrived: nothing to answer. Go back
	// to listening on the same user turn.
	s.cancelPrefetchLocked()
	s.discardedEmpty++
	s.emit(telemetry.TurnEvaluated, now, 0, 0, map[string]any{"discarded": "empty_transcript"})
	if s.d.Log != nil {
		s.d.Log.LogAttrs(context.Background(), slog.LevelWarn, "turn_discarded",
			slog.Uint64("turn", s.id.Turn()),
			slog.String("reason", "empty_transcript"),
			slog.Float64("speech_ms", round1(s.lastSpeechMs)),
			slog.Int64("audio_sample", now),
		)
	}
	_, _ = s.m.Apply(state.SpeechResumed)
}

func (s *Session) logTurnCommittedLocked(now int64, reason, text string, endpointMs float64, hasPartial bool) {
	if s.genLog == nil {
		return
	}
	attrs := []slog.Attr{slog.String("arm", s.d.Cfg.Endpoint.Arm)}
	if s.d.Caps.VAD != "" {
		attrs = append(attrs, slog.String("vad_strategy", s.d.Caps.VAD))
	}
	if s.d.Caps.Endpoint != "" {
		attrs = append(attrs, slog.String("endpoint_strategy", s.d.Caps.Endpoint))
	}
	attrs = append(attrs,
		slog.String("reason", reason),
		slog.Float64("endpoint_ms", round1(endpointMs)),
		slog.String("text", text),
		slog.Bool("has_partial", hasPartial),
		slog.Int64("audio_sample", now),
		slog.Float64("audio_ms", round1(clock.SamplesToMs(now))),
	)
	if s.speculativeHit {
		attrs = append(attrs,
			slog.Bool("speculative_hit", true),
			slog.Float64("speculative_saved_ms", round1(s.speculativeSavedMs)),
		)
	}
	s.genLog.LogAttrs(s.genCtx, slog.LevelInfo, "turn_committed", attrs...)
}
