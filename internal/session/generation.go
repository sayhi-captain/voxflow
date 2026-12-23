package session

import (
	"context"
	"fmt"
	"log/slog"
	"strings"
	"time"

	"github.com/sayhi-captain/voxflow/internal/clock"
	"github.com/sayhi-captain/voxflow/internal/lang"
	"github.com/sayhi-captain/voxflow/internal/provider"
	"github.com/sayhi-captain/voxflow/internal/state"
	"github.com/sayhi-captain/voxflow/internal/telemetry"
)

// buildLLMRequestLocked constructs an LLMRequest from current session state
// without mutating s.hist.
//
// When appendUserToHist is true (speculative prefetch), userText is appended to
// a private copy of the history slice and Tools are ALWAYS omitted so prefetch
// remains strictly side-effect-free.
// When appendUserToHist is false (committed turns and post-tool follow-ups),
// Tools are included when includeTools is true and Deps.Tools is non-empty.
func (s *Session) buildLLMRequestLocked(turn, gen uint64, userText string, appendUserToHist, includeTools bool) provider.LLMRequest {
	histLen := len(s.hist)
	var h []provider.Message
	if appendUserToHist && userText != "" {
		total := histLen + 1
		start := 0
		if total > s.maxHistory {
			start = total - s.maxHistory
		}
		h = make([]provider.Message, 0, total-start)
		if start < histLen {
			h = append(h, s.hist[start:]...)
		}
		h = append(h, provider.Message{Role: "user", Content: userText})
	} else {
		src := s.hist
		if len(src) > s.maxHistory {
			src = src[len(src)-s.maxHistory:]
		}
		h = append([]provider.Message(nil), src...)
	}
	// Never start a truncated history window with an orphaned tool result.
	for len(h) > 0 && h[0].Role == "tool" {
		h = h[1:]
	}
	sys := s.d.System
	isMulti := strings.EqualFold(s.lang, "multi") || strings.Contains(s.lang, ",")
	turnLang := lang.ResolveTurnLanguage(s.detectedLang, userText)
	if isMulti || (s.lang != "" && turnLang != "" && lang.BaseTag(turnLang) != lang.BaseTag(s.lang)) {
		rule := "LANGUAGE RULE: Reply naturally in the same language (or code-switched language mix) as the user's latest message, regardless of earlier turns."
		if turnLang != "" && !strings.EqualFold(turnLang, "multi") {
			rule = "LANGUAGE RULE: The user's latest message uses BCP-47 language " + turnLang + ". Reply naturally in that language (matching any code-switching naturally), regardless of earlier turns."
		}
		if sys != "" {
			sys = rule + "\n\n" + sys
		} else {
			sys = rule
		}
	} else if s.lang != "" {
		if sys != "" {
			sys += " "
		}
		sys += "Preferred language (BCP-47): " + strings.TrimSpace(s.lang) + ". Reply in this language unless the user speaks another language."
	}
	req := provider.LLMRequest{
		Tags:     state.Tags{Session: s.d.ID, CallUUID: s.d.CallUUID, TurnID: turn, GenID: gen},
		UserText: userText,
		System:   sys,
		History:  h,
	}
	if !appendUserToHist && includeTools && len(s.d.Tools) > 0 {
		req.Tools = append([]provider.ToolDef(nil), s.d.Tools...)
	}
	return req
}

func (s *Session) onRoute(gen uint64) {
	s.mu.Lock()
	if s.closed || !s.id.AcceptAgent(gen) {
		s.mu.Unlock()
		return
	}
	s.routeTs = s.now()
	ctx := s.genCtx
	req := s.buildLLMRequestLocked(s.id.Turn(), gen, s.userText, false, true)
	s.mu.Unlock()
	sink := func(c provider.LLMChunk) { s.onLLM(gen, c) }
	if err := s.d.LLM.Generate(ctx, req, sink); err != nil {
		sink(provider.LLMChunk{Err: err})
	}
}

func (s *Session) onLLM(gen uint64, c provider.LLMChunk) {
	if s.d.STTS != nil {
		s.onLLMStream(gen, c)
		return
	}
	if len(c.ToolCalls) > 0 {
		s.handleToolCalls(gen, c)
		return
	}
	s.mu.Lock()
	if s.closed || !s.id.AcceptAgent(gen) || s.llmSeen {
		s.mu.Unlock()
		return
	}
	s.llmSeen = true
	s.llmTs = s.now()
	s.firstChunkSentTs = s.llmTs
	s.genStage = "tts"
	s.emit(telemetry.LLMFirstToken, s.llmTs, gen, clock.SamplesToMs(s.llmTs-s.routeTs), nil)
	ctx := s.genCtx
	req := provider.TTSRequest{Tags: state.Tags{Session: s.d.ID, TurnID: s.id.Turn(), GenID: gen}, Text: c.Text, Language: s.effectiveLanguageLocked()}
	s.mu.Unlock()
	_ = s.d.TTS.Synthesize(ctx, req, func(a provider.TTSAudio) { s.onTTS(gen, a) })
}

// onLLMStream is the live path: chunk deltas into sentences and stream them
// into one TTS context.
type llmStreamPlan struct {
	chunks   []string
	ttsIn    provider.TTSInput
	needOpen bool
	ctx      context.Context
	req      provider.TTSRequest
}

func (s *Session) onLLMStream(gen uint64, c provider.LLMChunk) {
	if len(c.ToolCalls) > 0 {
		s.handleToolCalls(gen, c)
		return
	}
	s.mu.Lock()
	plan, ok := s.consumeLLMChunkLocked(gen, c)
	s.mu.Unlock()
	if !ok {
		return
	}
	in := plan.ttsIn
	if plan.needOpen {
		in = s.ensureTTSOpen(plan.ctx, gen, plan.req)
	}
	if in == nil {
		return
	}
	s.pushTTSChunks(plan.ctx, gen, in, plan.chunks, c.Final)
}

func (s *Session) consumeLLMChunkLocked(gen uint64, c provider.LLMChunk) (llmStreamPlan, bool) {
	if s.closed || !s.id.AcceptAgent(gen) {
		return llmStreamPlan{}, false
	}
	if c.Err != nil {
		s.failGenLocked(gen, "llm", c.Err)
		return llmStreamPlan{}, false
	}
	now := s.now()
	if c.Reasoning && !s.llmSeen {
		s.genStage = "llm_reasoning"
	}
	if c.ReasoningDur > 0 {
		s.llmReasoningMs = float64(c.ReasoningDur.Microseconds()) / 1000.0
	}
	if c.Reasoning && c.Text == "" && !c.Final && !c.EndCall {
		return llmStreamPlan{}, false
	}
	clean, foundMarker := s.stripEndCallMarkerLocked(c.Text, c.Final)
	if c.EndCall || foundMarker {
		s.endCallPending = true
	}
	if !s.llmSeen && clean != "" {
		s.llmSeen = true
		s.llmTs = now
		s.genStage = "llm_stream"
		s.emit(telemetry.LLMFirstToken, now, gen, clock.SamplesToMs(now-s.routeTs), nil)
	}
	s.reply.WriteString(clean)
	if clean != "" {
		s.notifyTextDelta("agent", clean)
	}
	chunks := s.chunk.Feed(clean)
	if c.Final {
		if r := s.chunk.Flush(); r != "" {
			chunks = append(chunks, r)
		}
		if strings.TrimSpace(s.reply.String()) == "" {
			if s.endCallPending {
				// Model requested hangup with no extra spoken text.
				s.requestHangupLocked("agent_hangup")
				return llmStreamPlan{}, false
			}
			s.failGenLocked(gen, "llm", errEmptyReply)
			return llmStreamPlan{}, false
		}
	}
	return llmStreamPlan{
		chunks:   chunks,
		ttsIn:    s.ttsIn,
		needOpen: s.ttsIn == nil && len(chunks) > 0,
		ctx:      s.genCtx,
		req:      provider.TTSRequest{Tags: state.Tags{Session: s.d.ID, TurnID: s.id.Turn(), GenID: gen}, Language: s.effectiveLanguageLocked()},
	}, true
}

func (s *Session) ensureTTSOpen(ctx context.Context, gen uint64, req provider.TTSRequest) provider.TTSInput {
	openStart := time.Now()
	opened, err := s.d.STTS.Open(ctx, req, func(a provider.TTSAudio) { s.onTTSStream(gen, a) })
	openMs := float64(time.Since(openStart).Microseconds()) / 1000.0
	s.mu.Lock()
	defer s.mu.Unlock()
	if err != nil {
		s.failGenLocked(gen, "tts", err)
		return nil
	}
	if s.closed || !s.id.AcceptAgent(gen) { // cancelled while connecting; ctx cancel stops the adapter
		return nil
	}
	s.ttsIn = opened
	s.ttsOpenMs = openMs
	s.genStage = "tts"
	return opened
}

func (s *Session) pushTTSChunks(ctx context.Context, gen uint64, in provider.TTSInput, chunks []string, final bool) {
	for _, ch := range chunks {
		if !s.pushOneTTSChunk(ctx, gen, in, ch) {
			return
		}
	}
	if final {
		if err := in.Push("", true); err != nil {
			s.mu.Lock()
			s.failGenLocked(gen, "tts", err)
			s.mu.Unlock()
		}
	}
}

func (s *Session) pushOneTTSChunk(ctx context.Context, gen uint64, in provider.TTSInput, ch string) bool {
	s.mu.Lock()
	if s.closed || !s.id.AcceptAgent(gen) {
		s.mu.Unlock()
		return false
	}
	idx := s.chunkIdx
	s.chunkIdx++
	firstSentenceMs := s.recordTTSChunkSentLocked(gen, idx, len([]rune(ch)))
	ttsOpenMs := s.ttsOpenMs
	glog := s.genLog
	s.mu.Unlock()

	if glog != nil {
		attrs := []slog.Attr{
			slog.Int("chunk_idx", idx),
			slog.Int("chars", len([]rune(ch))),
		}
		if idx == 0 {
			attrs = append(attrs,
				slog.Float64("s4_first_sentence_ms", round1(firstSentenceMs)),
				slog.Float64("tts_open_ms", round1(ttsOpenMs)),
			)
		}
		glog.LogAttrs(ctx, slog.LevelInfo, "tts_request_sent", attrs...)
	}
	if err := in.Push(ch, false); err != nil {
		s.mu.Lock()
		s.failGenLocked(gen, "tts", err)
		s.mu.Unlock()
		return false
	}
	return true
}

func (s *Session) recordTTSChunkSentLocked(gen uint64, idx, chars int) float64 {
	if idx != 0 {
		return 0
	}
	sentNow := s.now()
	s.firstChunkSentTs = sentNow
	var firstSentenceMs float64
	if s.llmTs > 0 {
		firstSentenceMs = clock.SamplesToMs(sentNow - s.llmTs)
	}
	s.emit(telemetry.TTSRequestSent, sentNow, gen, firstSentenceMs, map[string]any{
		"chunk_idx":            idx,
		"chars":                chars,
		"s4_first_sentence_ms": firstSentenceMs,
	})
	return firstSentenceMs
}

func (s *Session) onTTSStream(gen uint64, a provider.TTSAudio) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.closed || !s.id.AcceptAgent(gen) {
		return
	}
	if a.Err != nil {
		s.failGenLocked(gen, "tts", a.Err)
		return
	}
	if len(a.WordTimestamps) > 0 {
		s.wordSpans = append(s.wordSpans, a.WordTimestamps...)
	}
	if len(a.PCM) > 0 {
		s.ttsAudioSeen = true
		s.stopFillerTimerLocked()
		s.pcm = append(s.pcm, a.PCM...)
	}
	if a.Final {
		s.ttsDone = true
	}
}

// failGenLocked handles a provider failure for the live generation. Before any
// audio is out the turn is abandoned and the call returns to Listening; once
// audio is playing, synthesis stops and what is already queued plays out.
func (s *Session) failGenLocked(gen uint64, component string, err error) {
	s.emit(telemetry.InferenceDegraded, s.now(), gen, 0, map[string]any{"component": component, "error": err.Error()})
	endCall := s.endCallPending
	switch s.m.State() {
	case state.Thinking:
		if !endCall && s.tryPlayErrorFallbackLocked(component) {
			return
		}
		if _, e := s.m.Apply(state.LateContinuation); e != nil {
			return
		}
		if s.route != nil {
			s.route.Stop()
		}
		s.genCancel()
		s.id.CancelGen(gen)
		s.dropTurnHistoryLocked()
		s.userText = "" // the user was not answered; they will have to repeat
		s.resetGenLocked()
		if endCall {
			// LLM already decided to end the call before TTS failed: still hang up
			// cleanly instead of stranding the caller in Listening.
			s.requestHangupLocked("agent_hangup")
		}
	case state.Speaking, state.InterruptPending:
		s.genFailed = true
		s.genCancel()
		s.ttsDone = true
	}
}

func (s *Session) tryPlayErrorFallbackLocked(component string) bool {
	if s.firstFrame || len(s.pcm) > 0 || s.d.Fillers == nil || s.d.Out == nil {
		return false
	}
	langTag := s.effectiveLanguageLocked()
	clip, ok := s.d.Fillers.PickError(langTag)
	if !ok || len(clip.PCM) == 0 {
		return false
	}
	s.stopFillerTimerLocked()
	if s.route != nil {
		s.route.Stop()
	}
	s.genFailed = true
	s.ttsDone = true
	s.genCancel()
	s.pcm = append(s.pcm, clip.PCM...)
	if s.genLog != nil {
		s.genLog.LogAttrs(s.genCtx, slog.LevelWarn, "error_fallback_played",
			slog.String("component", component),
			slog.String("clip", clip.Name),
			slog.String("language", langTag),
			slog.Int("samples", len(clip.PCM)),
		)
	}
	return true
}

func (s *Session) dropTurnHistoryLocked() {
	if s.genHistStart >= 0 && s.genHistStart <= len(s.hist) {
		s.hist = s.hist[:s.genHistStart]
	} else if n := len(s.hist); n > 0 && s.hist[n-1].Role == "user" {
		s.hist = s.hist[:n-1]
	}
	s.appendSideEffectAuditsLocked(true)
}

func (s *Session) appendSideEffectAuditsLocked(includeCompleted bool) {
	if includeCompleted {
		for _, se := range s.turnSideEffects {
			var note string
			if se.outcome == "timed_out" {
				note = fmt.Sprintf("[note: side-effect tool %s (idempotency_key=%s) timed out before turn rollback and may have completed; verify status before retrying]", se.name, se.idempotencyKey)
			} else {
				note = fmt.Sprintf("[note: side-effect tool %s (idempotency_key=%s) already completed before turn rollback (result: %s); do not execute again unless user asks for a new action]", se.name, se.idempotencyKey, se.summary)
			}
			s.hist = append(s.hist, provider.Message{
				Role:    "assistant",
				Content: note,
			})
		}
	}
	for _, se := range s.inFlightSideEffects {
		s.hist = append(s.hist, provider.Message{
			Role:    "assistant",
			Content: fmt.Sprintf("[note: side-effect tool %s (idempotency_key=%s) was already dispatched before user interrupted; verify status before retrying]", se.name, se.idempotencyKey),
		})
	}
	s.turnSideEffects = nil
	s.inFlightSideEffects = nil
}
