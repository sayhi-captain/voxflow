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
// Scope: fixed-silence endpointing, committed generations only, and "late
// continuation" (user resumes before any agent audio). Barge-in against an
// audible agent (InterruptPending, cancel/fade/flush, history truncation) is
// Phase 2: while the agent is Speaking, user speech is recorded on the
// timeline but neither cancels playback nor is transcribed into the next turn.
//
// Concurrency: all methods are safe for concurrent use. Provider calls are
// made with the session lock released, so providers may invoke their sink
// synchronously. Deps.Rec and Deps.OnText are called WITH the lock held and
// must not block or call back into the session.
package session

import (
	"context"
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

	// Live-call additions. Zero values keep the Phase-0 mock behaviour.

	// STTS selects the streaming TTS path (requires Out).
	STTS provider.StreamingTTS
	// System is the LLM system prompt.
	System string
	// RequireText discards turns whose transcript is empty (noise) instead of
	// answering them, and stops no-speech timeouts from generating replies.
	RequireText bool
	// Out receives 20 ms (320-sample) PCM frames from PumpFrame. The slice is
	// only valid during the call.
	Out func(frame []int16)
	// OnText reports transcript lines ("user" at commit, "agent" at the end of
	// a reply). Must not block.
	OnText func(role, text string)
}

// Stats is a snapshot of session counters.
type Stats struct {
	State      state.State
	Turn       uint64
	StaleUser  uint64
	StaleAgent uint64
}

type Session struct {
	mu sync.Mutex
	d  Deps
	m  state.Machine
	id state.IDs

	tTrigger int64 // samples
	noSpeech int64 // samples
	routeDur time.Duration
	closed   bool
	started  bool

	// user side
	userSpeaking  bool
	pendingEnd    bool // a speech end is waiting to be endpointed
	endTs         int64
	spokeThisTurn bool
	turnOpenedAt  int64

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
	route     clock.Timer
	done      clock.Timer

	speechEndTs int64
	commitTs    int64
	routeTs     int64
	llmTs       int64
	llmSeen     bool

	// live streaming path
	chunk      chunker.Chunker
	reply      strings.Builder
	ttsIn      provider.TTSInput
	pcm        []int16
	ttsDone    bool
	firstFrame bool
	frame      [audio.Frame20ms]int16
}

// New builds a session. Call Start before feeding it.
func New(d Deps) *Session {
	c := d.Cfg
	return &Session{
		d:        d,
		tTrigger: clock.MsToSamples(int64(c.Endpoint.TTriggerMs)),
		noSpeech: clock.MsToSamples(int64(c.Endpoint.NoSpeechTimeoutMs)),
		routeDur: time.Duration(c.Providers.MockRouteMs) * time.Millisecond,
	}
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
		switch s.m.State() {
		case state.EvaluatingEOU:
			_, _ = s.m.Apply(state.SpeechResumed)
		case state.Thinking:
			s.lateContinuationLocked()
		}
	case vad.EventSpeechEnd:
		s.emit(telemetry.VADSpeechEnd, r.EventTs, 0, 0, map[string]any{"decided_at": r.PtsSamples + audio.VADBlock})
		s.d.Policy.OnSpeechEnd(r.EventTs)
		s.userSpeaking = false
		s.pendingEnd = true
		s.endTs = r.EventTs
	}
}

// OnASR consumes a partial or final transcript. While the agent is speaking
// the session does not listen (no barge-in yet), so results are dropped; this
// also stops echo of the agent's own voice from becoming the next user turn.
func (s *Session) OnASR(r provider.ASRResult) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.closed || !s.started || r.Text == "" {
		return
	}
	if s.m.State() == state.Speaking {
		return
	}
	typ := telemetry.ASRPartial
	if r.Final {
		typ = telemetry.ASRFinal
		s.finals = append(s.finals, r.Text)
		s.interim = ""
	} else {
		s.interim = r.Text
	}
	s.emit(typ, s.now(), 0, 0, map[string]any{"text": r.Text})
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

	if s.m.State() == state.Listening {
		switch {
		case s.pendingEnd && !s.userSpeaking && now-s.endTs >= s.tTrigger:
			_, _ = s.m.Apply(state.SilenceTrigger)
			finalize = true
		case !s.pendingEnd && !s.userSpeaking && !s.spokeThisTurn && now-s.turnOpenedAt >= s.noSpeech:
			s.emit(telemetry.UserSilenceTimeout, now, 0, 0, nil)
			if s.d.RequireText {
				s.turnOpenedAt = now // live: nothing to answer; just re-arm the timeout
			} else {
				s.commitLocked(now, s.turnOpenedAt, "no_speech", state.NoSpeechTimeout)
			}
		}
	}
	if s.m.State() == state.EvaluatingEOU {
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

// ---- commit and generation -------------------------------------------------

func (s *Session) resetGenLocked() {
	s.chunk = chunker.Chunker{}
	s.reply.Reset()
	s.ttsIn = nil
	s.pcm = nil
	s.ttsDone = false
	s.firstFrame = false
	s.llmSeen = false
}

// commitLocked closes the user turn and starts a committed generation.
func (s *Session) commitLocked(now, speechEnd int64, reason string, trig state.Trigger) {
	text := s.peekUserTextLocked()
	if s.d.RequireText && text == "" && trig == state.CommitReady {
		// Noise, or a transcript that never arrived: nothing to answer. Go back
		// to listening on the same user turn.
		s.emit(telemetry.TurnEvaluated, now, 0, 0, map[string]any{"discarded": "empty_transcript"})
		_, _ = s.m.Apply(state.SpeechResumed)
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
	s1 := clock.SamplesToMs(now - speechEnd)
	s.emit(telemetry.TurnCommitted, now, gen, s1, map[string]any{
		"arm": s.d.Cfg.Endpoint.Arm, "reason": reason, "speech_end_ts": speechEnd,
	})
	s.route = s.d.Clock.AfterFunc(s.routeDur, func() { s.onRoute(gen) })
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
	if len(h) > maxHistory {
		h = h[len(h)-maxHistory:]
	}
	req := provider.LLMRequest{
		Tags:     state.Tags{Session: s.d.ID, TurnID: s.id.Turn(), GenID: gen},
		UserText: s.userText,
		System:   s.d.System,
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
	s.emit(telemetry.LLMFirstToken, s.llmTs, gen, clock.SamplesToMs(s.llmTs-s.routeTs), nil)
	ctx := s.genCtx
	req := provider.TTSRequest{Tags: state.Tags{Session: s.d.ID, TurnID: s.id.Turn(), GenID: gen}, Text: c.Text}
	s.mu.Unlock()
	_ = s.d.TTS.Synthesize(ctx, req, func(a provider.TTSAudio) { s.onTTS(gen, a) })
}

// onLLMStream is the live path: chunk deltas into sentences and stream them
// into one TTS context.
func (s *Session) onLLMStream(gen uint64, c provider.LLMChunk) {
	s.mu.Lock()
	if s.closed || !s.id.AcceptAgent(gen) {
		s.mu.Unlock()
		return
	}
	if c.Err != nil {
		s.failGenLocked(gen, "llm", c.Err)
		s.mu.Unlock()
		return
	}
	now := s.now()
	if !s.llmSeen && c.Text != "" {
		s.llmSeen = true
		s.llmTs = now
		s.emit(telemetry.LLMFirstToken, now, gen, clock.SamplesToMs(now-s.routeTs), nil)
	}
	s.reply.WriteString(c.Text)
	chunks := s.chunk.Feed(c.Text)
	if c.Final {
		if r := s.chunk.Flush(); r != "" {
			chunks = append(chunks, r)
		}
		if strings.TrimSpace(s.reply.String()) == "" {
			s.failGenLocked(gen, "llm", errEmptyReply)
			s.mu.Unlock()
			return
		}
	}
	in := s.ttsIn
	needOpen := in == nil && len(chunks) > 0
	ctx := s.genCtx
	req := provider.TTSRequest{Tags: state.Tags{Session: s.d.ID, TurnID: s.id.Turn(), GenID: gen}}
	s.mu.Unlock()

	if needOpen {
		opened, err := s.d.STTS.Open(ctx, req, func(a provider.TTSAudio) { s.onTTSStream(gen, a) })
		s.mu.Lock()
		if err != nil {
			s.failGenLocked(gen, "tts", err)
			s.mu.Unlock()
			return
		}
		if s.closed || !s.id.AcceptAgent(gen) { // cancelled while connecting; ctx cancel stops the adapter
			s.mu.Unlock()
			return
		}
		s.ttsIn = opened
		in = opened
		s.mu.Unlock()
	}
	if in == nil {
		return
	}
	for _, ch := range chunks {
		if err := in.Push(ch, false); err != nil {
			s.mu.Lock()
			s.failGenLocked(gen, "tts", err)
			s.mu.Unlock()
			return
		}
	}
	if c.Final {
		if err := in.Push("", true); err != nil {
			s.mu.Lock()
			s.failGenLocked(gen, "tts", err)
			s.mu.Unlock()
		}
	}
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
		if !s.firstFrame {
			if _, err := s.m.Apply(state.FirstTTSFrame); err != nil {
				s.mu.Unlock()
				return
			}
			s.firstFrame = true
			s.clearUserTextLocked() // anything transcribed so far is stale or echo
			now := s.now()
			s.emit(telemetry.TTSFirstAudio, now, gen, clock.SamplesToMs(now-s.speechEndTs), map[string]any{
				"s1_endpoint_ms": clock.SamplesToMs(s.commitTs - s.speechEndTs),
				"s2_text_ms":     0.0,
				"s3_route_ms":    clock.SamplesToMs(s.routeTs - s.commitTs),
				"s4_generate_ms": clock.SamplesToMs(s.llmTs - s.routeTs),
				"s5_synth_ms":    clock.SamplesToMs(now - s.llmTs),
			})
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
	stages := map[string]any{
		"s1_endpoint_ms": clock.SamplesToMs(s.commitTs - s.speechEndTs),
		"s2_text_ms":     0.0, // NullASR: transcript never gates the commit
		"s3_route_ms":    clock.SamplesToMs(s.routeTs - s.commitTs),
		"s4_generate_ms": clock.SamplesToMs(s.llmTs - s.routeTs),
		"s5_synth_ms":    clock.SamplesToMs(now - s.llmTs),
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
	s.emit(telemetry.TTSCompleted, now, gen, 0, nil)
	if reply := strings.TrimSpace(s.reply.String()); reply != "" {
		s.hist = append(s.hist, provider.Message{Role: "assistant", Content: reply})
		s.notifyText("agent", reply)
	}
	s.id.CancelGen(gen)
	s.genCancel()
	s.resetGenLocked()
	s.userText = ""
	// Next user turn opens. Speech heard while the agent was talking is
	// carried over and becomes the start of that turn (design 4.5 L2 item 7).
	s.id.NextTurn()
	s.turnOpenedAt = now
	s.spokeThisTurn = s.userSpeaking || s.pendingEnd
}

// lateContinuationLocked handles user speech after commit but before any
// agent audio: cancel the generation and reopen the SAME user turn, merging
// the committed text with whatever the user says next.
func (s *Session) lateContinuationLocked() {
	if _, err := s.m.Apply(state.LateContinuation); err != nil {
		return
	}
	gen := s.gen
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
	s.emit(telemetry.TTSCancelled, s.now(), gen, 0, map[string]any{"reason": "late_continuation"})
}

// Stats returns a snapshot of counters.
func (s *Session) Stats() Stats {
	s.mu.Lock()
	defer s.mu.Unlock()
	return Stats{State: s.m.State(), Turn: s.id.Turn(), StaleUser: s.id.StaleUser, StaleAgent: s.id.StaleAgent}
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
