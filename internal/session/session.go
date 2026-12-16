// Package session is the Phase-0 per-call orchestrator: it joins VAD events,
// an endpoint policy, the turn state machine and mock providers into the
// canonical 5-stage server timeline (design 5.1).
//
// Scope: fixed-silence endpointing, committed generations only, and "late
// continuation" (user resumes before any agent audio). Barge-in against an
// audible agent (InterruptPending, cancel/fade/flush) is Phase 2: while the
// agent is Speaking, user speech is recorded on the timeline but does not
// cancel playback.
//
// Concurrency: all methods are safe for concurrent use. Provider calls are
// made with the session lock released, so providers may invoke their sink
// synchronously.
package session

import (
	"context"
	"sync"
	"time"

	"github.com/sayhi-captain/voxflow/internal/arbiter"
	"github.com/sayhi-captain/voxflow/internal/audio"
	"github.com/sayhi-captain/voxflow/internal/clock"
	"github.com/sayhi-captain/voxflow/internal/experiment"
	"github.com/sayhi-captain/voxflow/internal/provider"
	"github.com/sayhi-captain/voxflow/internal/state"
	"github.com/sayhi-captain/voxflow/internal/telemetry"
	"github.com/sayhi-captain/voxflow/internal/vad"
)

// Deps are the collaborators of one session.
type Deps struct {
	ID     uint32
	Clock  clock.Clock
	Cfg    experiment.Config
	Policy arbiter.Endpoint
	ASR    provider.StreamingASR // optional; Finalize is called at t_trigger
	LLM    provider.LLM
	TTS    provider.TTS
	Rec    telemetry.Recorder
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

	// agent side (one generation at a time in Phase 0)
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
			s.commitLocked(now, s.turnOpenedAt, "no_speech", state.NoSpeechTimeout)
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

// commitLocked closes the user turn and starts a committed generation.
func (s *Session) commitLocked(now, speechEnd int64, reason string, trig state.Trigger) {
	if _, err := s.m.Apply(trig); err != nil {
		return
	}
	s.speechEndTs = speechEnd
	s.commitTs = now
	s.llmSeen = false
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
	req := provider.LLMRequest{Tags: state.Tags{Session: s.d.ID, TurnID: s.id.Turn(), GenID: gen}}
	s.mu.Unlock()
	_ = s.d.LLM.Generate(ctx, req, func(c provider.LLMChunk) { s.onLLM(gen, c) })
}

func (s *Session) onLLM(gen uint64, c provider.LLMChunk) {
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
	if _, err := s.m.Apply(state.TTSCompleted); err != nil {
		return
	}
	now := s.now()
	s.emit(telemetry.TTSCompleted, now, gen, 0, nil)
	s.id.CancelGen(gen)
	s.genCancel()
	// Next user turn opens. Speech heard while the agent was talking is
	// carried over and becomes the start of that turn (design 4.5 L2 item 7).
	s.id.NextTurn()
	s.turnOpenedAt = now
	s.spokeThisTurn = s.userSpeaking || s.pendingEnd
}

// lateContinuationLocked handles user speech after commit but before any
// agent audio: cancel the generation and reopen the SAME user turn.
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
