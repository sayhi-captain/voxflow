package session

import (
	"context"
	"log/slog"
	"math"

	"github.com/sayhi-captain/voxflow/internal/arbiter"
	"github.com/sayhi-captain/voxflow/internal/audio"
	"github.com/sayhi-captain/voxflow/internal/clock"
	"github.com/sayhi-captain/voxflow/internal/experiment"
	"github.com/sayhi-captain/voxflow/internal/provider"
	"github.com/sayhi-captain/voxflow/internal/state"
	"github.com/sayhi-captain/voxflow/internal/telemetry"
)

func (s *Session) pHi() float64 {
	if s.d.Cfg.Endpoint.PHi > 0 {
		return s.d.Cfg.Endpoint.PHi
	}
	return experiment.Default().Endpoint.PHi
}

// maxTurnPredictorSamples caps raw audio sent to PredictTurn at 8 s.
const maxTurnPredictorSamples = 8 * audio.SampleRate

// asrFinalGraceSamples is the maximum extra time (450 ms) we hold a
// ready-to-commit live turn when ASR still has an unfinalized interim
// transcript (has_partial=true) or pending post-resume ASR, letting trailing
// words arrive before commit.
const asrFinalGraceSamples = 450 * audio.SampleRate / 1000

// partialReevalDebounceSamples rate-limits partial-triggered text-only EOU
// re-evaluations during EvaluatingEOU so rapid streaming partial updates do
// not flood the inference worker.
const partialReevalDebounceSamples = 200 * audio.SampleRate / 1000

type turnPredDispatch struct {
	predictor provider.TurnPredictor
	ctx       context.Context
	req       provider.TurnRequest
	turn      uint64
	seq       uint64
}

func (s *Session) cancelPredictionLocked() {
	seq := s.predSeq
	if s.predCancel != nil {
		s.predCancel()
		seq++
	}
	s.predState = predState{predSeq: seq}
}

func (s *Session) preparePredictionLocked() (turnPredDispatch, bool) {
	if s.d.Predictor == nil {
		return turnPredDispatch{}, false
	}
	s.cancelPredictionLocked()
	s.predSeq++
	seq := s.predSeq
	ctx, cancel := context.WithCancel(s.ctx)
	s.predCancel = cancel
	s.predInFlight = true
	s.predDispatchedAt = s.now()
	turn := s.id.Turn()
	userText := s.peekUserTextLocked()
	textUnfinalized := s.interim != ""
	asrConf := s.lastASRConfidence
	if textUnfinalized {
		// Never attach an earlier finalized clause's confidence to a live partial.
		asrConf = 0
	}
	// If the user resumed speaking after an earlier clause and streaming ASR
	// has not delivered any new words for the new speech segment yet, evaluate
	// audio-only so stale pre-resume text cannot override low acoustic EOU.
	staleMasked := s.hasStalePreResumeTextLocked()
	if staleMasked {
		userText = ""
		asrConf = 0
		textUnfinalized = false
	}
	s.lastPredText = userText
	s.lastPredUnfinalized = textUnfinalized
	s.lastPredStaleMasked = staleMasked
	req := provider.TurnRequest{
		Tags:            state.Tags{Session: s.d.ID, TurnID: turn},
		AgentText:       s.lastAgentText,
		UserText:        userText,
		Language:        s.effectiveLanguageLocked(),
		ASRConfidence:   asrConf,
		TextUnfinalized: textUnfinalized,
	}
	if s.d.RawAudio != nil {
		req.PCM16 = s.d.RawAudio(maxTurnPredictorSamples)
	}
	return turnPredDispatch{
		predictor: s.d.Predictor,
		ctx:       ctx,
		req:       req,
		turn:      turn,
		seq:       seq,
	}, true
}

func (s *Session) prepareTextReevalLocked(cachedAudioProb float64) (turnPredDispatch, bool) {
	if s.d.Predictor == nil {
		return turnPredDispatch{}, false
	}
	if s.predCancel != nil {
		s.predCancel()
		s.predCancel = nil
	}
	s.predSeq++
	seq := s.predSeq
	ctx, cancel := context.WithCancel(s.ctx)
	s.predCancel = cancel
	s.predInFlight = true
	s.predDispatchedAt = s.now()
	s.predPendingTextReeval = false
	s.hasPauseAudioProb = true
	s.pauseAudioProb = cachedAudioProb
	turn := s.id.Turn()
	userText := s.peekUserTextLocked()
	s.lastPredText = userText
	textUnfinalized := s.interim != ""
	s.lastPredUnfinalized = textUnfinalized
	s.lastPredStaleMasked = false
	asrConf := s.lastASRConfidence
	if textUnfinalized {
		asrConf = 0
	}
	req := provider.TurnRequest{
		Tags:               state.Tags{Session: s.d.ID, TurnID: turn},
		AgentText:          s.lastAgentText,
		UserText:           userText,
		Language:           s.effectiveLanguageLocked(),
		ASRConfidence:      asrConf,
		TextUnfinalized:    textUnfinalized,
		HasCachedAudioProb: true,
		CachedAudioProb:    cachedAudioProb,
	}
	return turnPredDispatch{
		predictor: s.d.Predictor,
		ctx:       ctx,
		req:       req,
		turn:      turn,
		seq:       seq,
	}, true
}

func (s *Session) dispatchPrediction(d turnPredDispatch) {
	if d.predictor == nil {
		return
	}
	sink := func(res provider.TurnResult) { s.onTurnPrediction(d.turn, d.seq, res) }
	if err := d.predictor.PredictTurn(d.ctx, d.req, sink); err != nil {
		sink(provider.TurnResult{Err: err})
	}
}

// Tick evaluates endpointing at the current clock position. Call once per
// 32 ms VAD tick, after OnVAD for the same tick.
func (s *Session) Tick() {
	var (
		finalize bool
		predDisp turnPredDispatch
		hasPred  bool
		bcDisp   *bcDispatch
		adoptPF  *prefetchState
	)
	s.mu.Lock()
	if s.closed || !s.started || s.hangupRequested {
		s.mu.Unlock()
		return
	}
	now := s.now()
	switch s.m.State() {
	case state.Listening:
		finalize = s.tickListeningLocked(now)
		if finalize && s.d.Predictor != nil {
			predDisp, hasPred = s.preparePredictionLocked()
		}
	case state.EvaluatingEOU:
		sig, hasSig := s.policySignalsLocked()
		if s.partialGraceUntil > 0 {
			if !s.hasPendingASRLocked() || now >= s.partialGraceUntil {
				speechEnd := s.partialGraceSpeechEnd
				s.partialGraceUntil = 0
				s.partialGraceSpeechEnd = 0
				s.pendingEnd = false
				adoptPF = s.commitLocked(now, speechEnd, "silence", state.CommitReady, sig, hasSig)
			}
		} else if d := s.d.Policy.Tick(now); d.Commit {
			if s.d.RequireText && s.hasPendingASRLocked() {
				// Audio-Text Synchronization Barrier: hold commit briefly while
				// streaming ASR either holds an unfinalized partial or has not
				// yet emitted any transcript update for the latest speech segment.
				s.partialGraceUntil = now + asrFinalGraceSamples
				s.partialGraceSpeechEnd = d.SpeechEndTs
			} else {
				s.pendingEnd = false
				adoptPF = s.commitLocked(now, d.SpeechEndTs, "silence", state.CommitReady, sig, hasSig)
			}
		}
	case state.Speaking, state.InterruptPending:
		if s.barge != nil && s.barge.Enabled() {
			st := s.m.State()
			d := s.barge.Tick(st == state.Speaking, st == state.InterruptPending, now)
			bcDisp = s.handleBargeDecisionLocked(d, now)
		}
	}
	asr := s.d.ASR
	sctx := s.ctx
	s.mu.Unlock()

	// ASR.Finalize, async TurnPredictor, BackchannelClassifier, and prefetch flush run outside the lock.
	if adoptPF != nil {
		s.drainPrefetch(adoptPF)
	}
	if finalize {
		if asr != nil {
			_ = asr.Finalize(sctx)
		}
		if hasPred {
			s.dispatchPrediction(predDisp)
		}
	}
	s.dispatchBackchannel(bcDisp)
}

func (s *Session) onTurnPrediction(turnID, seq uint64, res provider.TurnResult) {
	var (
		predDisp turnPredDispatch
		hasPred  bool
		pfDisp   prefetchDispatch
		hasPF    bool
	)
	s.mu.Lock()
	if s.closed {
		s.mu.Unlock()
		return
	}
	if !s.id.AcceptUser(turnID) || seq != s.predSeq {
		s.emit(telemetry.StaleDropped, s.now(), 0, 0, map[string]any{"kind": "turn_prediction", "turn_id": turnID})
		s.mu.Unlock()
		return
	}
	s.predInFlight = false
	pendingReeval := s.predPendingTextReeval
	s.predPendingTextReeval = false
	now := s.now()
	if res.Err != nil {
		s.emit(telemetry.InferenceDegraded, now, 0, 0, map[string]any{
			"component": "turn_predictor",
			"error":     res.Err.Error(),
		})
		if s.d.Log != nil {
			s.d.Log.LogAttrs(context.Background(), slog.LevelWarn, "inference_degraded",
				slog.Uint64("turn", turnID),
				slog.String("component", "turn_predictor"),
				slog.String("error", res.Err.Error()),
			)
		}
		if pendingReeval && s.m.State() == state.EvaluatingEOU && s.d.Predictor != nil {
			if curText := s.peekUserTextLocked(); curText != "" && (curText != s.lastPredText || (s.lastPredUnfinalized && s.interim == "")) {
				predDisp, hasPred = s.preparePredictionLocked()
			}
		}
		s.mu.Unlock()
		if hasPred {
			s.dispatchPrediction(predDisp)
		}
		return
	}
	if s.m.State() != state.EvaluatingEOU {
		s.mu.Unlock()
		return
	}
	if !s.hasPauseAudioProb {
		s.hasPauseAudioProb = true
		s.pauseAudioProb = res.AudioProb
	}
	s.hasLastEOUProb = true
	s.lastEOUProb = res.EOUProb
	if pa, ok := s.d.Policy.(arbiter.ProbAware); ok {
		pa.OnEOUProb(res.EOUProb, turnID, now)
	}
	payload := map[string]any{
		"eou_prob":   res.EOUProb,
		"audio_prob": res.AudioProb,
		"text_prob":  res.TextProb,
	}
	if res.ModelVersion != "" {
		payload["model_version"] = res.ModelVersion
	}
	if res.InferMs > 0 {
		payload["infer_ms"] = res.InferMs
	}
	if res.AudioInferMs > 0 {
		payload["audio_infer_ms"] = res.AudioInferMs
	}
	if res.TextInferMs > 0 {
		payload["text_infer_ms"] = res.TextInferMs
	}
	if res.QueueMs > 0 {
		payload["queue_ms"] = res.QueueMs
	}
	if s.predDispatchedAt > 0 && now >= s.predDispatchedAt {
		if rttMs := round1(clock.SamplesToMs(now - s.predDispatchedAt)); rttMs > 0 {
			payload["uds_rtt_ms"] = rttMs
		}
	}
	sig, ok := s.policySignalsLocked()
	attachPolicySignals(payload, sig, ok)
	s.emit(telemetry.TurnEvaluated, now, 0, float64(res.InferMs), payload)
	if s.d.Log != nil {
		attrs := []slog.Attr{
			slog.Uint64("turn", turnID),
			slog.Float64("eou_prob", math.Round(res.EOUProb*10000)/10000),
			slog.Float64("audio_prob", math.Round(res.AudioProb*10000)/10000),
			slog.Float64("text_prob", math.Round(res.TextProb*10000)/10000),
			slog.Uint64("infer_ms", uint64(res.InferMs)),
			slog.Uint64("queue_ms", uint64(res.QueueMs)),
		}
		if res.AudioInferMs > 0 {
			attrs = append(attrs, slog.Uint64("audio_infer_ms", uint64(res.AudioInferMs)))
		}
		if res.TextInferMs > 0 {
			attrs = append(attrs, slog.Uint64("text_infer_ms", uint64(res.TextInferMs)))
		}
		if s.lastPredText != "" {
			attrs = append(attrs, slog.String("user_text", s.lastPredText))
		}
		if s.lastPredUnfinalized {
			attrs = append(attrs, slog.Bool("text_unfinalized", true))
		}
		if s.lastPredStaleMasked {
			attrs = append(attrs, slog.Bool("stale_text_masked", true))
		}
		if langTag := s.effectiveLanguageLocked(); langTag != "" {
			attrs = append(attrs, slog.String("lang", langTag))
		}
		if res.ModelVersion != "" {
			attrs = append(attrs, slog.String("model_version", res.ModelVersion))
		}
		s.d.Log.LogAttrs(context.Background(), slog.LevelInfo, "turn_evaluated", attrs...)
	}
	if pendingReeval && s.d.Predictor != nil {
		if curText := s.peekUserTextLocked(); curText != "" && (curText != s.lastPredText || (s.lastPredUnfinalized && s.interim == "")) {
			predDisp, hasPred = s.prepareTextReevalLocked(s.pauseAudioProb)
		}
	}
	if !hasPred {
		curText := s.peekUserTextLocked()
		if curText != "" && normalizePrefetchText(curText) == normalizePrefetchText(s.lastPredText) {
			pfDisp, hasPF = s.maybePreparePrefetchLocked(res.EOUProb, res.AudioProb)
		}
	}
	s.mu.Unlock()
	if hasPred {
		s.dispatchPrediction(predDisp)
	}
	if hasPF {
		s.dispatchPrefetch(pfDisp)
	}
}
