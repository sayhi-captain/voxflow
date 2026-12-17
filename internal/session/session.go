// Package session is the per-call orchestrator: it joins VAD events, an
// endpoint policy, the turn state machine and providers into the canonical
// 5-stage server timeline (design 5.1).
//
// Two provider modes share one state machine:
//
//   - Mock (Phase 0): clock-driven MockLLM/MockTTS, no transcript, no audio
//     payload. Used by the replay runner and the baseline.
//   - Live: real ASR text feeds the LLM; LLM deltas are chunked into sentences
//     and streamed into a StreamingTTS context; synthesized PCM is queued and
//     released as paced 20 ms frames by PumpFrame (called from the shared
//     pacer). Enabled by setting Deps.STTS and Deps.Out.
//
// Concurrency: all methods are safe for concurrent use. Provider calls are
// made with the session lock released, so providers may invoke their sink
// synchronously. Deps.Rec and Deps.OnText are called WITH the lock held and
// must not block or call back into the session.
package session

import (
	"context"
	"log/slog"
	"math"
	"strings"
	"sync"
	"time"

	"github.com/sayhi-captain/voxflow/internal/arbiter"
	"github.com/sayhi-captain/voxflow/internal/audio"
	"github.com/sayhi-captain/voxflow/internal/chunker"
	"github.com/sayhi-captain/voxflow/internal/clock"
	"github.com/sayhi-captain/voxflow/internal/experiment"
	"github.com/sayhi-captain/voxflow/internal/provider"
	"github.com/sayhi-captain/voxflow/internal/state"
	"github.com/sayhi-captain/voxflow/internal/telemetry"
	"github.com/sayhi-captain/voxflow/internal/vad"
)

// maxHistory bounds the messages sent to the LLM per request.
const maxHistory = 24

// EndCallMarker is a trailing control token the LLM may emit to hang up after
// its farewell message finishes playing. It is stripped before TTS/transcript.
const EndCallMarker = "[[END_CALL]]"

// postPlaybackEchoGuardMs ignores trailing ASR results from echo buffered
// while the agent was speaking if the user has not started speaking yet.
// Covers client playback buffering + acoustic path + ASR network RTT.
const postPlaybackEchoGuardMs = 700

// Capabilities identifies the active implementation of each pipeline module
// so structured logs can be compared directly after switching strategies.
type Capabilities struct {
	VAD      string // e.g. "energy", "silero"
	Endpoint string // e.g. "dynamic_lexical", "fixed", "smart_turn"
	BargeIn  string // e.g. "disabled", "backchannel_classifier"
	Intent   string // e.g. "direct_llm", "embed_fast_path"
	ASR      string // e.g. "deepgram/nova-3"
	LLM      string // e.g. "thinking_obj/deepseek-v4.1-flash"
	TTS      string // e.g. "cartesia/sonic-3"
}

// StrategyAttrs returns non-empty strategy fields as structured log attributes.
func (c Capabilities) StrategyAttrs() []slog.Attr {
	attrs := make([]slog.Attr, 0, 4)
	if c.VAD != "" {
		attrs = append(attrs, slog.String("vad_strategy", c.VAD))
	}
	if c.Endpoint != "" {
		attrs = append(attrs, slog.String("endpoint_strategy", c.Endpoint))
	}
	if c.BargeIn != "" {
		attrs = append(attrs, slog.String("barge_in_strategy", c.BargeIn))
	}
	if c.Intent != "" {
		attrs = append(attrs, slog.String("intent_strategy", c.Intent))
	}
	return attrs
}

// LogAttrs returns all non-empty capability fields as structured log attributes.
func (c Capabilities) LogAttrs() []slog.Attr {
	attrs := c.StrategyAttrs()
	if c.ASR != "" {
		attrs = append(attrs, slog.String("asr_cap", c.ASR))
	}
	if c.LLM != "" {
		attrs = append(attrs, slog.String("llm_cap", c.LLM))
	}
	if c.TTS != "" {
		attrs = append(attrs, slog.String("tts_cap", c.TTS))
	}
	return attrs
}

// Deps are the collaborators of one session.
type Deps struct {
	ID     uint32
	Clock  clock.Clock
	Cfg    experiment.Config
	Policy arbiter.Endpoint
	ASR    provider.StreamingASR // optional; Finalize is called at t_trigger
	LLM    provider.LLM
	TTS    provider.TTS // mock path (one-shot)
	Rec    telemetry.Recorder
	// Log, if set, receives structured server-side call logs pre-bound with call_id.
	Log *slog.Logger
	// Caps records the active capability module identifiers for structured logging.
	Caps Capabilities

	// Live-call additions. Zero values keep the Phase-0 mock behaviour.

	// STTS selects the streaming TTS path (requires Out).
	STTS provider.StreamingTTS
	// System is the LLM system prompt.
	System string
	// Language is the optional preferred language code (e.g. "en-US", "zh-CN", "multi").
	Language string
	// RequireText discards turns whose transcript is empty (noise) instead of
	// answering them, and stops no-speech timeouts from generating replies.
	RequireText bool
	// MaxSilenceTimeouts ends a live call after this many consecutive
	// NoSpeechTimeoutMs windows without user speech (0 disables).
	MaxSilenceTimeouts int
	// OnHangup is called (with lock held, must not block) when the session
	// decides to hang up automatically (reason: "agent_hangup" or "silence_timeout").
	OnHangup func(reason string)
	// MaxHistory bounds conversation messages sent to the LLM per request (0 = default 24).
	MaxHistory int
	// PostPlaybackEchoGuardMs ignores trailing ASR echo for this window after
	// TTSCompleted when the user is not speaking (0 = default 700).
	PostPlaybackEchoGuardMs int
	// ChunkerCfg configures streaming TTS sentence chunking (zero = defaults).
	ChunkerCfg chunker.Config
	// Out receives 20 ms (320-sample) PCM frames from PumpFrame. The slice is
	// only valid during the call.
	Out func(frame []int16)
	// OnText reports transcript lines ("user" at commit, "agent" at the end of
	// a reply). Must not block.
	OnText func(role, text string)
}

// Stats is a snapshot of session counters.
type Stats struct {
	State          state.State
	Turn           uint64
	StaleUser      uint64
	StaleAgent     uint64
	TurnsAnswered  uint64
	Cancelled      uint64
	DiscardedEmpty uint64
}

type Session struct {
	mu sync.Mutex
	d  Deps
	m  state.Machine
	id state.IDs

	tTrigger         int64 // samples
	noSpeech         int64 // samples
	routeDur         time.Duration
	maxHistory       int
	echoGuardSamples int64
	chunkCfg         chunker.Config
	lang             string
	closed           bool
	started          bool

	hangupRequested bool
	silenceTimeouts int

	// call-level summary counters
	turnsAnswered  uint64
	cancelledCount uint64
	discardedEmpty uint64

	// user side
	userSpeaking   bool
	pendingEnd     bool // a speech end is waiting to be endpointed
	endTs          int64
	lastSpeechMs   float64
	spokeThisTurn  bool
	turnOpenedAt   int64
	echoGuardUntil int64

	// transcript of the turn in progress
	finals  []string
	interim string
	carry   string // text restored after a late continuation
	// userText is the committed turn's text, kept until the reply completes so
	// a late continuation can merge it with what the user says next.
	userText string

	hist []provider.Message

	// agent side (one generation at a time)
	gen       uint64
	genCtx    context.Context
	genCancel context.CancelFunc
	genLog    *slog.Logger
	genStage  string // "llm_headers", "llm_stream", or "tts"
	route     clock.Timer
	done      clock.Timer

	speechEndTs      int64
	commitTs         int64
	routeTs          int64
	llmTs            int64
	firstChunkSentTs int64
	firstAudioTs     int64
	llmReasoningMs   float64
	chunkIdx         int
	llmSeen          bool
	speechInThinking bool // VAD detected speech while Thinking; waits for ASR when RequireText

	// live streaming path
	chunk          chunker.Chunker
	reply          strings.Builder
	markerBuf      string
	endCallPending bool
	ttsIn          provider.TTSInput
	pcm            []int16
	ttsDone        bool
	firstFrame     bool
	frame          [audio.Frame20ms]int16
}

// New builds a session. Call Start before feeding it.
func New(d Deps) *Session {
	c := d.Cfg
	mh := d.MaxHistory
	if mh <= 0 {
		mh = maxHistory
	}
	egMs := d.PostPlaybackEchoGuardMs
	if egMs <= 0 {
		egMs = postPlaybackEchoGuardMs
	}
	return &Session{
		d:                d,
		tTrigger:         clock.MsToSamples(int64(c.Endpoint.TTriggerMs)),
		noSpeech:         clock.MsToSamples(int64(c.Endpoint.NoSpeechTimeoutMs)),
		routeDur:         time.Duration(c.Providers.MockRouteMs) * time.Millisecond,
		maxHistory:       mh,
		echoGuardSamples: clock.MsToSamples(int64(egMs)),
		chunkCfg:         d.ChunkerCfg,
		lang:             d.Language,
	}
}

// SetLanguage updates the active conversation language for subsequent LLM turns.
func (s *Session) SetLanguage(lang string) {
	s.mu.Lock()
	s.lang = lang
	s.mu.Unlock()
}

func (s *Session) now() int64 { return s.d.Clock.NowSamples() }

func (s *Session) emit(typ telemetry.EventType, ts int64, gen uint64, latencyMs float64, payload map[string]any) {
	s.d.Rec.Emit(telemetry.Event{
		Type: typ, Session: s.d.ID, TsSamples: ts,
		TurnID: s.id.Turn(), GenID: gen, LatencyMs: latencyMs, Payload: payload,
	})
}

func (s *Session) notifyText(role, text string) {
	if s.d.OnText != nil {
		s.d.OnText(role, text)
	}
}

func (s *Session) updatePolicyTextLocked() {
	if ta, ok := s.d.Policy.(arbiter.TextAware); ok {
		ta.OnText(s.peekUserTextLocked())
	}
}

func round1(v float64) float64 { return math.Round(v*10) / 10 }

// Start opens the first user turn and emits SessionStarted carrying the run
// manifest (may be nil).
func (s *Session) Start(m *telemetry.Manifest) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.started {
		return
	}
	s.started = true
	_, _ = s.m.Apply(state.SessionStartedNoGreeting)
	s.id.NextTurn()
	s.turnOpenedAt = s.now()
	p := map[string]any{"config_hash": s.d.Cfg.Hash(), "arm": s.d.Cfg.Endpoint.Arm}
	if m != nil {
		p["manifest"] = m
	}
	s.emit(telemetry.SessionStarted, s.now(), 0, 0, p)
}

// ---- user side -------------------------------------------------------------

// IsSpeaking reports whether the agent is currently playing audio.
func (s *Session) IsSpeaking() bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.m.State() == state.Speaking
}

func (s *Session) requestHangupLocked(reason string) {
	if s.hangupRequested || s.closed {
		return
	}
	s.hangupRequested = true
	if s.d.OnHangup != nil {
		s.d.OnHangup(reason)
	}
}

// OnVAD consumes one per-block VAD result for this session.
func (s *Session) OnVAD(r vad.Result) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.closed || !s.started {
		return
	}
	switch r.Event {
	case vad.EventSpeechStart:
		s.emit(telemetry.VADSpeechStart, r.EventTs, 0, 0, nil)
		s.d.Policy.OnSpeechStart(r.EventTs)
		s.userSpeaking = true
		s.pendingEnd = false
		s.spokeThisTurn = true
		s.silenceTimeouts = 0
		switch s.m.State() {
		case state.EvaluatingEOU:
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
		s.emit(telemetry.VADSpeechEnd, r.EventTs, 0, 0, map[string]any{"decided_at": r.PtsSamples + audio.VADBlock})
		s.d.Policy.OnSpeechEnd(r.EventTs)
		s.userSpeaking = false
		s.pendingEnd = true
		s.endTs = r.EventTs
		s.lastSpeechMs = r.SpeechMs
		if s.d.Log != nil {
			s.d.Log.LogAttrs(context.Background(), slog.LevelDebug, "vad_speech_end",
				slog.Uint64("turn", s.id.Turn()),
				slog.Float64("speech_ms", round1(r.SpeechMs)),
				slog.Float64("peak_db", round1(r.PeakDB)),
				slog.Int64("audio_sample", r.EventTs),
				slog.Float64("audio_ms", round1(clock.SamplesToMs(r.EventTs))),
			)
		}
	}
}

// OnASR consumes a partial or final transcript. While the agent is speaking
// the session does not listen (no barge-in yet), so results are dropped; this
// also stops echo of the agent's own voice from becoming the next user turn.
func (s *Session) OnASR(r provider.ASRResult) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.shouldIgnoreASRLocked(r) {
		return
	}
	if s.d.RequireText && s.m.State() == state.Thinking {
		s.lateContinuationLocked()
	}
	s.silenceTimeouts = 0
	now := s.now()
	typ := s.recordASRTextLocked(r, now)
	s.updatePolicyTextLocked()
	payload := map[string]any{"text": r.Text}
	if r.Language != "" {
		payload["lang"] = r.Language
	}
	if r.Confidence > 0 {
		payload["conf"] = r.Confidence
	}
	s.emit(typ, now, 0, 0, payload)
}

func (s *Session) shouldIgnoreASRLocked(r provider.ASRResult) bool {
	if s.closed || !s.started || r.Text == "" || s.m.State() == state.Speaking {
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
		if !s.userSpeaking && !s.spokeThisTurn && !r.Final {
			// Drop stray interim results when no user speech has been detected
			// yet in this turn (prevents delayed echo from polluting s.interim).
			return true
		}
	case state.Thinking:
		if !s.speechInThinking {
			// Trailing ASR result from the already-committed utterance.
			return true
		}
	}
	return false
}

func (s *Session) recordASRTextLocked(r provider.ASRResult, now int64) telemetry.EventType {
	if !r.Final {
		s.interim = r.Text
		return telemetry.ASRPartial
	}
	s.finals = append(s.finals, r.Text)
	s.interim = ""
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
	s.updatePolicyTextLocked()
}

// Tick evaluates endpointing at the current clock position. Call once per
// 32 ms VAD tick, after OnVAD for the same tick.
func (s *Session) Tick() {
	var finalize bool
	s.mu.Lock()
	if s.closed || !s.started {
		s.mu.Unlock()
		return
	}
	now := s.now()
	switch s.m.State() {
	case state.Listening:
		finalize = s.tickListeningLocked(now)
	case state.EvaluatingEOU:
		if d := s.d.Policy.Tick(now); d.Commit {
			s.pendingEnd = false
			s.commitLocked(now, d.SpeechEndTs, "silence", state.CommitReady)
		}
	}
	asr := s.d.ASR
	s.mu.Unlock()

	// ASR.Finalize at t_trigger (design 4.5 L1) runs outside the lock.
	if finalize && asr != nil {
		_ = asr.Finalize(context.Background())
	}
}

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
		s.commitLocked(now, s.turnOpenedAt, "no_speech", state.NoSpeechTimeout)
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
	s.genLog = nil
}

// stripEndCallMarkerLocked removes EndCallMarker from streamed LLM text while
// holding back only a trailing prefix that could still complete the marker.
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
	if !final {
		maxCheck := len(EndCallMarker) - 1
		if len(buf) < maxCheck {
			maxCheck = len(buf)
		}
		for n := maxCheck; n > 0; n-- {
			if strings.HasPrefix(EndCallMarker, buf[len(buf)-n:]) {
				s.markerBuf = buf[len(buf)-n:]
				buf = buf[:len(buf)-n]
				break
			}
		}
	}
	return buf, found
}

// commitLocked closes the user turn and starts a committed generation.
func (s *Session) commitLocked(now, speechEnd int64, reason string, trig state.Trigger) {
	hasPartial := s.interim != ""
	text := s.peekUserTextLocked()
	if s.d.RequireText && text == "" && trig == state.CommitReady {
		s.discardEmptyTurnLocked(now)
		return
	}
	if _, err := s.m.Apply(trig); err != nil {
		return
	}
	s.clearUserTextLocked()
	s.userText = text
	if text != "" {
		s.hist = append(s.hist, provider.Message{Role: "user", Content: text})
		s.notifyText("user", text)
	}
	s.resetGenLocked()
	s.speechEndTs = speechEnd
	s.commitTs = now
	s.gen = s.id.StartGen(false)
	gen := s.gen
	s.genCtx, s.genCancel = context.WithCancel(context.Background())
	s.genStage = "llm_headers"
	if s.d.Log != nil {
		s.genLog = s.d.Log.With(slog.Uint64("turn", s.id.Turn()), slog.Uint64("gen", gen))
	}
	s1 := clock.SamplesToMs(now - speechEnd)
	s.emit(telemetry.TurnCommitted, now, gen, s1, map[string]any{
		"arm": s.d.Cfg.Endpoint.Arm, "reason": reason, "speech_end_ts": speechEnd,
	})
	s.logTurnCommittedLocked(now, reason, text, s1, hasPartial)
	s.route = s.d.Clock.AfterFunc(s.routeDur, func() { s.onRoute(gen) })
}

func (s *Session) discardEmptyTurnLocked(now int64) {
	// Noise, or a transcript that never arrived: nothing to answer. Go back
	// to listening on the same user turn.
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
	s.genLog.LogAttrs(s.genCtx, slog.LevelInfo, "turn_committed", attrs...)
}

func (s *Session) onRoute(gen uint64) {
	s.mu.Lock()
	if s.closed || !s.id.AcceptAgent(gen) {
		s.mu.Unlock()
		return
	}
	s.routeTs = s.now()
	ctx := s.genCtx
	h := s.hist
	if len(h) > s.maxHistory {
		h = h[len(h)-s.maxHistory:]
	}
	sys := s.d.System
	if s.lang != "" && s.lang != "multi" {
		if sys != "" {
			sys += " "
		}
		sys += "Preferred language: " + s.lang + ". Reply in this language unless the user explicitly asks to speak another language."
	}
	req := provider.LLMRequest{
		Tags:     state.Tags{Session: s.d.ID, TurnID: s.id.Turn(), GenID: gen},
		UserText: s.userText,
		System:   sys,
		History:  append([]provider.Message(nil), h...),
	}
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
	req := provider.TTSRequest{Tags: state.Tags{Session: s.d.ID, TurnID: s.id.Turn(), GenID: gen}, Text: c.Text}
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
	s.mu.Lock()
	plan, ok := s.consumeLLMChunkLocked(gen, c)
	s.mu.Unlock()
	if !ok {
		return
	}
	in := plan.ttsIn
	if plan.needOpen {
		in = s.ensureTTSOpen(gen, plan.ctx, plan.req)
	}
	if in == nil {
		return
	}
	s.pushTTSChunks(gen, plan.ctx, in, plan.chunks, c.Final)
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
		req:      provider.TTSRequest{Tags: state.Tags{Session: s.d.ID, TurnID: s.id.Turn(), GenID: gen}},
	}, true
}

func (s *Session) ensureTTSOpen(gen uint64, ctx context.Context, req provider.TTSRequest) provider.TTSInput {
	opened, err := s.d.STTS.Open(ctx, req, func(a provider.TTSAudio) { s.onTTSStream(gen, a) })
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
	s.genStage = "tts"
	return opened
}

func (s *Session) pushTTSChunks(gen uint64, ctx context.Context, in provider.TTSInput, chunks []string, final bool) {
	for _, ch := range chunks {
		if !s.pushOneTTSChunk(gen, ctx, in, ch) {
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

func (s *Session) pushOneTTSChunk(gen uint64, ctx context.Context, in provider.TTSInput, ch string) bool {
	s.mu.Lock()
	if s.closed || !s.id.AcceptAgent(gen) {
		s.mu.Unlock()
		return false
	}
	idx := s.chunkIdx
	s.chunkIdx++
	firstSentenceMs := s.recordTTSChunkSentLocked(gen, idx, len([]rune(ch)))
	glog := s.genLog
	s.mu.Unlock()

	if glog != nil {
		attrs := []slog.Attr{
			slog.Int("chunk_idx", idx),
			slog.Int("chars", len([]rune(ch))),
		}
		if idx == 0 {
			attrs = append(attrs, slog.Float64("s4_first_sentence_ms", round1(firstSentenceMs)))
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
	if len(a.PCM) > 0 {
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
	switch s.m.State() {
	case state.Thinking:
		if _, e := s.m.Apply(state.LateContinuation); e != nil {
			return
		}
		if s.route != nil {
			s.route.Stop()
		}
		s.genCancel()
		s.id.CancelGen(gen)
		s.dropLastUserMsgLocked()
		s.userText = "" // the user was not answered; they will have to repeat
		s.resetGenLocked()
	case state.Speaking:
		s.genCancel()
		s.ttsDone = true
	}
}

func (s *Session) dropLastUserMsgLocked() {
	if n := len(s.hist); n > 0 && s.hist[n-1].Role == "user" {
		s.hist = s.hist[:n-1]
	}
}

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
	if (st != state.Thinking && st != state.Speaking) || s.gen == 0 || s.id.Live() != s.gen {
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
		n := copy(s.frame[:], s.pcm)
		for i := n; i < audio.Frame20ms; i++ {
			s.frame[i] = 0
		}
		s.pcm = s.pcm[n:]
		out := s.d.Out
		s.mu.Unlock()
		out(s.frame[:])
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
	if !s.userSpeaking {
		s.pendingEnd = false // discard any noise blip that ended during Thinking
	}
	now := s.now()
	s.firstAudioTs = now
	e2eMs := clock.SamplesToMs(now - s.speechEndTs)
	firstSentenceMs, ttsTTFBMs := s.ttsLatencyMsLocked(now)
	s.emit(telemetry.TTSFirstAudio, now, gen, e2eMs, map[string]any{
		"s1_endpoint_ms":       clock.SamplesToMs(s.commitTs - s.speechEndTs),
		"s2_text_ms":           0.0,
		"s3_route_ms":          clock.SamplesToMs(s.routeTs - s.commitTs),
		"s4_generate_ms":       clock.SamplesToMs(s.llmTs - s.routeTs),
		"s4_first_sentence_ms": firstSentenceMs,
		"s5_tts_ttfb_ms":       ttsTTFBMs,
		"s5_synth_ms":          clock.SamplesToMs(now - s.llmTs),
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
	if _, err := s.m.Apply(state.TTSCompleted); err != nil {
		return
	}
	now := s.now()
	endCall := s.endCallPending
	s.turnsAnswered++
	s.emit(telemetry.TTSCompleted, now, gen, 0, nil)
	reply := strings.TrimSpace(s.reply.String())
	if reply != "" {
		s.hist = append(s.hist, provider.Message{Role: "assistant", Content: reply})
		s.notifyText("agent", reply)
	}
	s.logTurnSummaryLocked(reply)
	s.id.CancelGen(gen)
	s.genCancel()
	s.resetGenLocked()
	s.userText = ""
	if endCall {
		s.requestHangupLocked("agent_hangup")
		return
	}
	// Next user turn opens.
	s.id.NextTurn()
	s.turnOpenedAt = now
	if s.d.RequireText {
		// Live mode has no barge-in yet: clear any echo/noise speech state
		// left over from playback so we don't fire a phantom empty
		// TurnEvaluated immediately after TTSCompleted.
		s.pendingEnd = false
		s.spokeThisTurn = false
		s.clearUserTextLocked()
		s.echoGuardUntil = now + s.echoGuardSamples
	} else {
		// Mock baseline keeps speech heard during agent playback carried over.
		s.spokeThisTurn = s.userSpeaking || s.pendingEnd
	}
}

func (s *Session) logTurnSummaryLocked(reply string) {
	if s.genLog == nil || s.firstAudioTs <= 0 {
		return
	}
	firstSentenceMs, ttsTTFBMs := s.ttsLatencyMsLocked(s.firstAudioTs)
	sumAttrs := append(s.d.Caps.LogAttrs(),
		slog.Float64("e2e_ms", round1(clock.SamplesToMs(s.firstAudioTs-s.speechEndTs))),
		slog.Float64("s1_endpoint_ms", round1(clock.SamplesToMs(s.commitTs-s.speechEndTs))),
		slog.Float64("s3_route_ms", round1(clock.SamplesToMs(s.routeTs-s.commitTs))),
		slog.Float64("s4_llm_ttft_ms", round1(clock.SamplesToMs(s.llmTs-s.routeTs))),
		slog.Float64("s4_first_sentence_ms", round1(firstSentenceMs)),
		slog.Float64("s5_tts_ttfb_ms", round1(ttsTTFBMs)),
		slog.Float64("llm_reasoning_ms", round1(s.llmReasoningMs)),
		slog.String("agent_text", reply),
	)
	s.genLog.LogAttrs(s.genCtx, slog.LevelInfo, "turn_summary", sumAttrs...)
}

// lateContinuationLocked handles user speech after commit but before any
// agent audio: cancel the generation and reopen the SAME user turn, merging
// the committed text with whatever the user says next.
func (s *Session) lateContinuationLocked() {
	if _, err := s.m.Apply(state.LateContinuation); err != nil {
		return
	}
	gen := s.gen
	stage := s.genStage
	if stage == "" {
		stage = "llm_headers"
	}
	glog := s.genLog
	gctx := s.genCtx
	s.cancelledCount++
	if s.route != nil {
		s.route.Stop()
	}
	s.genCancel()
	s.id.CancelGen(gen)
	if s.userText != "" {
		s.dropLastUserMsgLocked()
		s.carry = s.userText
		s.userText = ""
	}
	s.resetGenLocked()
	now := s.now()
	if !s.userSpeaking && s.pendingEnd {
		// Speech already ended while we were waiting in Thinking for ASR;
		// re-arm the silence window from now so ASR.Finalize has time to flush
		// before commit instead of committing immediately on a partial transcript.
		s.endTs = now
		s.d.Policy.OnSpeechEnd(now)
	}
	s.emit(telemetry.TTSCancelled, now, gen, 0, map[string]any{"reason": "late_continuation", "stage": stage})
	if glog != nil {
		glog.LogAttrs(gctx, slog.LevelWarn, "generation_cancelled",
			slog.String("reason", "late_continuation"),
			slog.String("stage", stage),
		)
	}
}

// Stats returns a snapshot of counters.
func (s *Session) Stats() Stats {
	s.mu.Lock()
	defer s.mu.Unlock()
	return Stats{
		State:          s.m.State(),
		Turn:           s.id.Turn(),
		StaleUser:      s.id.StaleUser,
		StaleAgent:     s.id.StaleAgent,
		TurnsAnswered:  s.turnsAnswered,
		Cancelled:      s.cancelledCount,
		DiscardedEmpty: s.discardedEmpty,
	}
}

// Close hangs up. It is idempotent.
func (s *Session) Close() {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.closed {
		return
	}
	s.closed = true
	_, _ = s.m.Apply(state.Hangup)
	if s.genCancel != nil {
		s.genCancel()
	}
	if s.route != nil {
		s.route.Stop()
	}
	if s.done != nil {
		s.done.Stop()
	}
	s.emit(telemetry.SessionEnded, s.now(), 0, 0, map[string]any{
		"stale_user": s.id.StaleUser, "stale_agent": s.id.StaleAgent,
	})
}
