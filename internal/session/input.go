package session

import (
	"log/slog"
	"strings"

	"github.com/sayhi-captain/voxflow/internal/arbiter"
	"github.com/sayhi-captain/voxflow/internal/audio"
	"github.com/sayhi-captain/voxflow/internal/clock"
	"github.com/sayhi-captain/voxflow/internal/provider"
	"github.com/sayhi-captain/voxflow/internal/state"
	"github.com/sayhi-captain/voxflow/internal/telemetry"
	"github.com/sayhi-captain/voxflow/internal/vad"
)

// OnVAD consumes one per-block VAD result for this session.
func (s *Session) OnVAD(r vad.Result) {
	var bcDisp *bcDispatch
	s.mu.Lock()
	if s.closed || !s.started || s.hangupRequested {
		s.mu.Unlock()
		return
	}
	st := s.m.State()
	if (st == state.Speaking || st == state.InterruptPending) && s.barge != nil && s.barge.Enabled() {
		now := s.now()
		switch r.Event {
		case vad.EventSpeechStart:
			s.emit(telemetry.VADSpeechStart, r.EventTs, 0, 0, nil)
			s.userSpeaking = true
			s.silenceTimeouts = 0
		case vad.EventSpeechEnd:
			s.emitVADSpeechEndLocked(r)
			s.userSpeaking = false
			s.lastSpeechMs = r.SpeechMs
		}
		d := s.barge.OnVAD(r, st == state.Speaking, st == state.InterruptPending, now)
		bcDisp = s.handleBargeDecisionLocked(d, now)
		// If the user just finished a short barge-in utterance while still in
		// InterruptPending, flush streaming ASR immediately so we don't wait
		// 300-600 ms for vendor endpointing to deliver the transcript.
		var flushASR provider.StreamingASR
		if r.Event == vad.EventSpeechEnd && s.m.State() == state.InterruptPending && s.d.ASR != nil {
			flushASR = s.d.ASR
		}
		sctx := s.ctx
		s.mu.Unlock()
		if flushASR != nil {
			_ = flushASR.Finalize(sctx)
		}
		s.dispatchBackchannel(bcDisp)
		return
	}
	switch r.Event {
	case vad.EventSpeechStart:
		s.emit(telemetry.VADSpeechStart, r.EventTs, 0, 0, nil)
		s.d.Policy.OnSpeechStart(r.EventTs)
		s.userSpeaking = true
		s.lastVADSpeechAt = s.now()
		s.pendingEnd = false
		s.spokeThisTurn = true
		s.silenceTimeouts = 0
		if norm := normalizePrefetchText(s.peekUserTextLocked()); norm != "" {
			s.speechStartNormText = norm
			s.lastASRConfidence = 0
		}
		switch s.m.State() {
		case state.EvaluatingEOU:
			s.cancelPredictionLocked()
			s.cancelPrefetchLocked()
			s.partialGraceUntil = 0
			s.partialGraceSpeechEnd = 0
			sig, hasSig := s.policySignalsLocked()
			if s.adaptive != nil && s.endTs > 0 && r.EventTs > s.endTs && (!hasSig || !sig.DigitMode) {
				adj, ok := s.adaptive.OnSpeechResumed(clock.SamplesToMs(r.EventTs - s.endTs))
				s.applyAdaptiveLocked(adj, ok)
			}
			_, _ = s.m.Apply(state.SpeechResumed)
		case state.Thinking:
			if s.d.RequireText {
				// Live calls have real ASR: don't cancel the in-flight LLM on
				// raw VAD onset alone (noise/breath would abort and re-commit
				// s.carry in a loop). Wait for ASR to confirm new speech.
				s.speechInThinking = true
			} else {
				s.lateContinuationLocked()
			}
		}
	case vad.EventSpeechEnd:
		s.emitVADSpeechEndLocked(r)
		s.d.Policy.OnSpeechEnd(r.EventTs)
		s.userSpeaking = false
		s.lastVADSpeechAt = s.now()
		s.pendingEnd = true
		s.endTs = r.EventTs
		s.lastSpeechMs = r.SpeechMs
		if s.d.Log != nil {
			s.d.Log.LogAttrs(s.ctx, slog.LevelDebug, "vad_speech_end",
				slog.Uint64("turn", s.id.Turn()),
				slog.Float64("speech_ms", round1(r.SpeechMs)),
				slog.Float64("peak_db", round1(r.PeakDB)),
				slog.Int64("audio_sample", r.EventTs),
				slog.Float64("audio_ms", round1(clock.SamplesToMs(r.EventTs))),
			)
		}
	}
	s.mu.Unlock()
}

// OnASR consumes a partial or final transcript. When barge-in is enabled,
// transcripts arriving during Speaking / InterruptPending feed the barge-in
// arbiter (escape keywords + backchannel classification) and are promoted to
// the next user turn on confirmed interruption.
func (s *Session) OnASR(r provider.ASRResult) {
	var (
		bcDisp   *bcDispatch
		predDisp turnPredDispatch
		hasPred  bool
		adoptPF  *prefetchState
	)
	s.mu.Lock()
	if s.closed || !s.started || s.hangupRequested || r.Text == "" {
		s.mu.Unlock()
		return
	}
	st := s.m.State()
	if st == state.Speaking || st == state.InterruptPending {
		if s.barge == nil || !s.barge.Enabled() {
			s.mu.Unlock()
			return
		}
		if st == state.Speaking && !s.barge.AcceptingASR() {
			// Drop stale trailing ASR from the prior turn or speaker echo when no
			// echo-clean user speech onset is active in the current agent turn.
			s.emit(telemetry.StaleDropped, s.now(), s.gen, 0, map[string]any{"kind": "asr_during_speaking_no_onset"})
			s.mu.Unlock()
			return
		}
		now := s.now()
		s.updateDetectedLanguageLocked(r.Language, r.Text)
		typ := telemetry.ASRPartial
		if r.Final {
			if !isDuplicateASRFinal(s.bargeFinals, s.bargeLastFinalEnd, r, s.userSpeaking) {
				s.bargeFinals = append(s.bargeFinals, r.Text)
				if r.EndSamples > 0 {
					s.bargeLastFinalEnd = r.EndSamples
				}
			}
			s.bargeInterim = ""
			typ = telemetry.ASRFinal
		} else {
			s.bargeInterim = r.Text
		}
		payload := map[string]any{"text": r.Text, "during_playback": true}
		if r.Language != "" {
			payload["lang"] = r.Language
		}
		if r.Confidence > 0 {
			payload["conf"] = r.Confidence
		}
		lagMs := computeASRLagMs(now, r.EndSamples, 0)
		if lagMs > 0 {
			payload["asr_lag_ms"] = lagMs
		}
		s.emit(typ, now, s.gen, lagMs, payload)
		d := s.barge.OnASR(s.peekBargeTextLocked(), r.Final, st == state.Speaking, st == state.InterruptPending, now)
		bcDisp = s.handleBargeDecisionLocked(d, now)
		s.mu.Unlock()
		s.dispatchBackchannel(bcDisp)
		return
	}
	if s.shouldIgnoreASRLocked(r) {
		s.mu.Unlock()
		return
	}
	if s.d.RequireText && s.m.State() == state.Thinking {
		if !s.speechInThinking && s.committedWithPendingASR && r.Final {
			s.latePartialFinalizationLocked()
		} else {
			s.lateContinuationLocked()
		}
	}
	s.silenceTimeouts = 0
	now := s.now()
	if r.Final && r.Confidence > 0 {
		s.lastASRConfidence = r.Confidence
	}
	s.updateDetectedLanguageLocked(r.Language, r.Text)
	typ := s.recordASRTextLocked(r, now)
	s.updatePolicyTextLocked()
	payload := map[string]any{"text": r.Text}
	if r.Language != "" {
		payload["lang"] = r.Language
	}
	if r.Confidence > 0 {
		payload["conf"] = r.Confidence
	}
	sig, ok := s.policySignalsLocked()
	attachPolicySignals(payload, sig, ok)
	vadRef := int64(0)
	if s.m.State() == state.EvaluatingEOU {
		vadRef = s.endTs
	}
	lagMs := computeASRLagMs(now, r.EndSamples, vadRef)
	if lagMs > 0 {
		payload["asr_lag_ms"] = lagMs
	}
	s.emit(typ, now, 0, lagMs, payload)
	if s.m.State() == state.EvaluatingEOU {
		if r.Final && s.partialGraceUntil > 0 && !s.hasPendingASRLocked() {
			adoptPF, predDisp, hasPred = s.resolvePartialGraceFinalLocked(now, sig, ok)
		} else {
			curText := s.peekUserTextLocked()
			curNorm := normalizePrefetchText(curText)
			if s.prefetch != nil && curNorm != s.prefetch.normText {
				s.cancelPrefetchLocked()
			}
			if s.d.Predictor != nil && curText != "" {
				if r.Final {
					// Streaming ASR finals frequently arrive 100-300 ms after acoustic
					// speech end (after the initial PredictTurn ran on stale/partial
					// text, where heavy TextEOU is skipped by default). If a prediction
					// is still in flight, let it finish so we reuse its audio_prob
					// without queueing behind it; otherwise run a single finalized
					// text-only re-evaluation reusing the cached audio_prob.
					if curText != s.lastPredText || s.lastPredUnfinalized {
						if s.predInFlight {
							s.predPendingTextReeval = true
						} else if s.hasPauseAudioProb {
							predDisp, hasPred = s.prepareTextReevalLocked(s.pauseAudioProb)
						} else {
							predDisp, hasPred = s.preparePredictionLocked()
						}
					}
				} else if curNorm != normalizePrefetchText(s.lastPredText) {
					// Streaming ASR partials may carry newly completed words well
					// before is_final arrives. Queue or debounce a lightweight
					// text-only re-evaluation so low-EOU stale partials do not
					// stall endpointing for the full WMaxMs.
					if s.predInFlight {
						s.predPendingTextReeval = true
					} else if s.hasPauseAudioProb && (s.lastPartialReevalAt == 0 || now-s.lastPartialReevalAt >= partialReevalDebounceSamples) {
						s.lastPartialReevalAt = now
						predDisp, hasPred = s.prepareTextReevalLocked(s.pauseAudioProb)
					}
				}
			}
		}
	}
	s.mu.Unlock()
	if adoptPF != nil {
		s.drainPrefetch(adoptPF)
	}
	if hasPred {
		s.dispatchPrediction(predDisp)
	}
}

func (s *Session) shouldIgnoreASRLocked(r provider.ASRResult) bool {
	if s.closed || !s.started || r.Text == "" || s.m.State() == state.Speaking || s.m.State() == state.InterruptPending {
		return true
	}
	if !s.d.RequireText {
		return false
	}
	switch s.m.State() {
	case state.Listening:
		if s.now() < s.echoGuardUntil && !s.userSpeaking {
			// Delayed echo trailing out of ASR right after TTSCompleted.
			return true
		}
		if !s.userSpeaking && !s.spokeThisTurn {
			if !r.Final {
				// Drop stray interim results when no user speech has been detected
				// yet in this turn (prevents delayed echo from polluting s.interim).
				return true
			}
			// When neural Silero VAD is active and has not detected any speech
			// recently, drop phantom ASRFinal hallucinations on pure silence
			// (e.g. Whisper/Gladia "Thank you." / "Okay." at call startup).
			if s.d.Caps.VAD == "silero" && (s.lastVADSpeechAt == 0 || s.now()-s.lastVADSpeechAt > 2*clock.SampleRate) {
				s.emit(telemetry.StaleDropped, s.now(), 0, 0, map[string]any{
					"kind": "asr_silence_hallucination",
					"text": r.Text,
				})
				return true
			}
		}
	case state.Thinking:
		if !s.speechInThinking {
			// If the active generation committed while ASR was still pending
			// (unfinalized partial or awaiting post-resume ASR), accept a late
			// ASRFinal that expands or revises the committed text so trailing
			// words are not silently dropped; ignore finals that repeat it.
			if s.committedWithPendingASR && r.Final {
				combined := strings.TrimSpace(strings.TrimSpace(s.committedFinalPrefix + " " + r.Text))
				if normalizePrefetchText(combined) != normalizePrefetchText(s.userText) {
					return false
				}
			}
			// Trailing ASR result from the already-committed utterance.
			return true
		}
	}
	return false
}

func (s *Session) recordASRTextLocked(r provider.ASRResult, now int64) telemetry.EventType {
	if !r.Final {
		s.interim = r.Text
		if s.speechStartNormText != "" && normalizePrefetchText(s.peekUserTextLocked()) != s.speechStartNormText {
			s.speechStartNormText = ""
		}
		return telemetry.ASRPartial
	}
	if !isDuplicateASRFinal(s.finals, s.lastFinalEndSamples, r, s.userSpeaking) {
		s.finals = append(s.finals, r.Text)
		if r.EndSamples > 0 {
			s.lastFinalEndSamples = r.EndSamples
		}
	}
	s.interim = ""
	if s.speechStartNormText != "" && normalizePrefetchText(s.peekUserTextLocked()) != s.speechStartNormText {
		s.speechStartNormText = ""
	}
	if s.d.RequireText && s.m.State() == state.Listening && !s.userSpeaking {
		// ASR confirmed real speech even when energy VAD missed quiet
		// speech or after an earlier empty_transcript discard: arm
		// endpointing so the utterance is never stranded in s.finals.
		s.spokeThisTurn = true
		s.pendingEnd = true
		s.endTs = now
		s.d.Policy.OnSpeechEnd(now)
	}
	return telemetry.ASRFinal
}

// hasStalePreResumeTextLocked reports whether the user resumed speaking after
// prior text and streaming ASR has not yet produced any new normalized words
// (a delayed ASRFinal that only finalizes the pre-resume clause does not clear it).
func (s *Session) hasStalePreResumeTextLocked() bool {
	if s.speechStartNormText == "" || normalizePrefetchText(s.peekUserTextLocked()) != s.speechStartNormText {
		return false
	}
	if !s.userSpeaking && s.endTs > 0 && s.now()-s.endTs >= asrFinalGraceSamples {
		s.speechStartNormText = ""
		return false
	}
	return true
}

func (s *Session) resolvePartialGraceFinalLocked(now int64, sig arbiter.SignalSnapshot, hasSig bool) (*prefetchState, turnPredDispatch, bool) {
	speechEnd := s.partialGraceSpeechEnd
	s.partialGraceUntil = 0
	s.partialGraceSpeechEnd = 0
	curText := s.peekUserTextLocked()
	if s.d.Predictor != nil && curText != "" && (curText != s.lastPredText || s.lastPredUnfinalized) {
		// Re-arm the endpoint policy at the original acoustic speechEnd so the
		// finalized text_prob re-evaluation can commit on the next tick (high
		// EOU) or extend the silence window (low EOU on incomplete phrases).
		s.d.Policy.OnSpeechEnd(speechEnd)
		s.updatePolicyTextLocked()
		if s.prefetch != nil && normalizePrefetchText(curText) != s.prefetch.normText {
			s.cancelPrefetchLocked()
		}
		if s.predInFlight {
			s.predPendingTextReeval = true
			return nil, turnPredDispatch{}, false
		}
		if s.hasPauseAudioProb {
			disp, ok := s.prepareTextReevalLocked(s.pauseAudioProb)
			return nil, disp, ok
		}
		disp, ok := s.preparePredictionLocked()
		return nil, disp, ok
	}
	s.pendingEnd = false
	return s.commitLocked(now, speechEnd, "silence", state.CommitReady, sig, hasSig), turnPredDispatch{}, false
}

// hasAwaitingInitialASRLocked reports whether VAD observed speech in the current
// turn while streaming ASR has not emitted any transcript yet and the post-speech
// grace window has not elapsed.
func (s *Session) hasAwaitingInitialASRLocked() bool {
	if !s.d.RequireText || !s.spokeThisTurn || s.peekUserTextLocked() != "" {
		return false
	}
	if !s.userSpeaking && s.endTs > 0 && s.now()-s.endTs >= asrFinalGraceSamples {
		return false
	}
	return true
}

// hasPendingASRLocked reports whether the transcript clock has not yet caught
// up with the acoustic clock: ASR holds an unfinalized interim transcript, the
// user resumed speaking after prior text without new words yet, or VAD heard
// speech in this turn and ASR has not delivered its first transcript yet.
func (s *Session) hasPendingASRLocked() bool {
	return s.interim != "" || s.hasStalePreResumeTextLocked() || s.hasAwaitingInitialASRLocked()
}

func (s *Session) peekFinalPrefixLocked() string {
	parts := make([]string, 0, len(s.finals)+1)
	if s.carry != "" {
		parts = append(parts, s.carry)
	}
	parts = append(parts, s.finals...)
	return strings.TrimSpace(strings.Join(parts, " "))
}

func (s *Session) peekUserTextLocked() string {
	parts := make([]string, 0, len(s.finals)+2)
	if s.carry != "" {
		parts = append(parts, s.carry)
	}
	parts = append(parts, s.finals...)
	if s.interim != "" {
		parts = append(parts, s.interim)
	}
	return strings.TrimSpace(strings.Join(parts, " "))
}

func (s *Session) clearUserTextLocked() {
	s.finals = s.finals[:0]
	s.interim = ""
	s.carry = ""
	s.speechStartNormText = ""
	s.lastFinalEndSamples = 0
	s.lastASRConfidence = 0
	s.updatePolicyTextLocked()
}

func isDuplicateASRFinal(finals []string, lastEnd int64, r provider.ASRResult, userSpeaking bool) bool {
	if len(finals) == 0 {
		return false
	}
	prev := strings.TrimSpace(finals[len(finals)-1])
	cur := strings.TrimSpace(r.Text)
	if prev == "" || !strings.EqualFold(prev, cur) {
		return false
	}
	return !userSpeaking || (r.StartSamples > 0 && lastEnd > 0 && r.StartSamples < lastEnd)
}

func (s *Session) emitVADSpeechEndLocked(r vad.Result) {
	decidedAt := r.PtsSamples + audio.VADBlock
	payload := map[string]any{"decided_at": decidedAt}
	if r.SpeechMs > 0 {
		payload["speech_ms"] = round1(r.SpeechMs)
	}
	tailMs := 0.0
	if decidedAt > r.EventTs {
		tailMs = round1(clock.SamplesToMs(decidedAt - r.EventTs))
		payload["vad_tail_ms"] = tailMs
	}
	s.emit(telemetry.VADSpeechEnd, r.EventTs, 0, tailMs, payload)
}

func computeASRLagMs(now, endSamples, vadEndTs int64) float64 {
	if endSamples > 0 && now > endSamples {
		return round1(clock.SamplesToMs(now - endSamples))
	}
	if vadEndTs > 0 && now > vadEndTs {
		return round1(clock.SamplesToMs(now - vadEndTs))
	}
	return 0
}
