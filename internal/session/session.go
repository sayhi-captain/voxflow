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
	"github.com/sayhi-captain/voxflow/internal/chunker"
	"github.com/sayhi-captain/voxflow/internal/clock"
	"github.com/sayhi-captain/voxflow/internal/experiment"
	"github.com/sayhi-captain/voxflow/internal/lang"
	"github.com/sayhi-captain/voxflow/internal/provider"
	"github.com/sayhi-captain/voxflow/internal/state"
	"github.com/sayhi-captain/voxflow/internal/telemetry"
)

// maxHistory bounds the messages sent to the LLM per request.
const maxHistory = 24

// EndCallMarker is a trailing control token the LLM may emit to hang up after
// its farewell message finishes playing. It is stripped before TTS/transcript.
const (
	EndCallMarker     = "[[END_CALL]]"
	InterruptedMarker = "[interrupted]"
)

// postPlaybackEchoGuardMs ignores trailing ASR results from echo buffered
// while the agent was speaking if the user has not started speaking yet.
// Covers client playback buffering + acoustic path + ASR network RTT.
const postPlaybackEchoGuardMs = 700

// Capabilities identifies the active implementation of each pipeline module
// so structured logs can be compared directly after switching strategies.
type Capabilities struct {
	VAD      string // e.g. "energy", "silero"
	Endpoint string // e.g. "dynamic_lexical", "fixed", "dynamic_prob"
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
	ID        uint32
	CallUUID  string // optional globally unique call ID (UUID v4) for logs & tool idempotency
	Clock     clock.Clock
	Cfg       experiment.Config
	Policy    arbiter.Endpoint
	ASR       provider.StreamingASR  // optional; Finalize is called at t_trigger
	Predictor provider.TurnPredictor // optional; PredictTurn is dispatched asynchronously at t_trigger
	// RawAudio, if set, returns up to maxSamples of recent raw 16 kHz PCM for TurnPredictor.
	RawAudio func(maxSamples int) []int16
	LLM      provider.LLM
	TTS      provider.TTS // mock path (one-shot)
	Rec      telemetry.Recorder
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
	// OnTextDelta reports incremental streamed reply text (e.g. LLM chunks with
	// control markers stripped). Optional; must not block.
	OnTextDelta func(role, delta string)

	// Phase 2 full-duplex barge-in additions.
	// Backchannel classifies short overlap utterances as backchannel vs interrupt.
	Backchannel provider.BackchannelClassifier
	// BargeCfg overrides Cfg.Barge when non-zero.
	BargeCfg arbiter.BargeConfig
	// OnPlayoutControl emits duck/resume/flush directives to the transport layer.
	// Called with the session lock held; must not block.
	OnPlayoutControl func(ctrl PlayoutControl)
	// Phase 3 P0 low-latency additions.
	// EnablePrefetch starts a side-effect-free speculative LLM stream when
	// eou_prob >= Cfg.Endpoint.PPrefetch during EvaluatingEOU.
	EnablePrefetch bool
	// Fillers supplies optional pre-synthesized 16 kHz mono PCM16 filler clips
	// spliced into playback when FillerDelayMs elapses before first TTS audio.
	Fillers *FillerManager
	// FillerDelayMs is the wait threshold (in ms) after TurnCommitted before
	// splicing a pre-cached filler clip into playback (0 disables).
	FillerDelayMs int

	// Interruptible tool calling (function calling) additions.
	// Tools advertises callable functions to the LLM on committed turns
	// (always omitted during speculative prefetch so prefetch stays side-effect-free).
	Tools []provider.ToolDef
	// ToolExecutor executes tool calls using the generation's cancellable context.
	ToolExecutor provider.ToolExecutor
	// MaxToolRounds caps consecutive tool-calling rounds per turn (0 = default 4).
	MaxToolRounds int
	// ToolTimeout overrides the default per-tool execution timeout (0 = default 10s).
	ToolTimeout time.Duration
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

type predState struct {
	predCancel            context.CancelFunc
	predSeq               uint64
	predInFlight          bool
	predDispatchedAt      int64 // sample clock when current PredictTurn was dispatched
	predPendingTextReeval bool  // new ASR final arrived while a prediction was in flight
	hasPauseAudioProb     bool  // acoustic EOU probability cached for the active pause
	pauseAudioProb        float64
	hasLastEOUProb        bool // latest fused EOU probability for the active pause
	lastEOUProb           float64
	lastPredText          string // user transcript sent in the last PredictTurn for this pause
	lastPredUnfinalized   bool   // true when the last PredictTurn ran on an unfinalized partial
	lastPredStaleMasked   bool   // true when stale pre-resume text was masked during PredictTurn
	lastPartialReevalAt   int64  // sample clock of last partial-triggered text re-eval
	partialGraceUntil     int64  // non-zero while holding CommitReady for pending ASRFinal
	partialGraceSpeechEnd int64  // SpeechEndTs captured when the policy first decided to commit
}

type bargeState struct {
	barge             *arbiter.BargeArbiter
	adaptive          *arbiter.SessionAdapter
	fadeOutMs         int
	clientBufSamples  int64
	bcCancel          context.CancelFunc
	bcSeq             uint64
	bargeFinals       []string
	bargeInterim      string
	bargeLastFinalEnd int64
	bargeStartTs      int64
}

type genState struct {
	gen                 uint64
	genCtx              context.Context
	genCancel           context.CancelFunc
	genLog              *slog.Logger
	genStage            string // "llm_headers", "llm_stream", "tool_call", or "tts"
	genHistStart        int    // len(s.hist) before committing the active generation's user message (-1 = unset)
	genFailed           bool   // true if provider failed after playback started (e.g. during filler)
	toolRound           int
	inFlightSideEffects []sideEffectAudit // side-effect tools currently executing in this generation
	turnSideEffects     []sideEffectAudit // completed/timed-out side-effect tools preserved across rollback
	route               clock.Timer
	done                clock.Timer

	speechEndTs      int64
	commitTs         int64
	routeTs          int64
	llmTs            int64
	firstChunkSentTs int64
	firstAudioTs     int64
	llmReasoningMs   float64
	ttsOpenMs        float64
	chunkIdx         int
	llmSeen          bool
	speechInThinking bool // VAD detected speech while Thinking; waits for ASR when RequireText

	committedFinalPrefix    string // finalized prefix (carry + finals) before interim at commit time
	committedWithPendingASR bool   // true if the active generation committed while ASR was still pending

	// live streaming path
	chunk          chunker.Chunker
	reply          strings.Builder
	markerBuf      string
	endCallPending bool
	ttsIn          provider.TTSInput
	pcm            []int16
	ttsDone        bool
	firstFrame     bool
	sentSamples    int64
	ackedGen       uint64
	ackedSamples   int64
	wordSpans      []provider.WordTimestamp

	// Phase 3 speculative prefetch & pre-cached PCM filler state
	speculativeHit     bool
	speculativeSavedMs float64
	fillerTimer        clock.Timer
	fillerPlayed       bool
	ttsAudioSeen       bool
}

func newGenState(chunkCfg chunker.Config) genState {
	return genState{
		genHistStart: -1,
		chunk:        chunker.New(chunkCfg),
	}
}

// Session orchestrates one full-duplex voice call across VAD, endpointing,
// barge-in arbitration, LLM generation, and streaming TTS playout.
type Session struct {
	mu     sync.Mutex
	d      Deps
	m      state.Machine
	id     state.IDs
	ctx    context.Context
	cancel context.CancelFunc

	tTrigger         int64 // samples
	noSpeech         int64 // samples
	routeDur         time.Duration
	maxHistory       int
	maxToolRounds    int
	echoGuardSamples int64
	chunkCfg         chunker.Config
	lang             string
	detectedLang     string
	closed           bool
	started          bool

	hangupRequested bool
	silenceTimeouts int

	// call-level summary counters
	turnsAnswered  uint64
	cancelledCount uint64
	discardedEmpty uint64

	// user side
	userSpeaking    bool
	pendingEnd      bool // a speech end is waiting to be endpointed
	endTs           int64
	lastVADSpeechAt int64 // latest VAD SpeechStart/SpeechEnd sample timestamp
	lastSpeechMs    float64
	spokeThisTurn   bool
	turnOpenedAt    int64
	echoGuardUntil  int64

	// transcript of the turn in progress
	finals              []string
	interim             string
	carry               string // text restored after a late continuation
	speechStartNormText string // normalized text at latest SpeechStart (detects stale pre-resume text)
	lastASRConfidence   float64
	lastFinalEndSamples int64
	// userText is the committed turn's text, kept until the reply completes so
	// a late continuation can merge it with what the user says next.
	userText      string
	lastAgentText string

	hist []provider.Message

	// Phase 3 speculative prefetch state (spans EvaluatingEOU -> Thinking handoff)
	prefetch    *prefetchState
	prefetchSeq uint64

	predState
	bargeState
	genState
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
	barge, err := arbiter.NewBargeArbiter(resolveBargeConfig(d))
	if err != nil {
		barge, _ = arbiter.NewBargeArbiter(arbiter.DefaultBargeConfig())
	}
	var adaptive *arbiter.SessionAdapter
	if d.RequireText {
		baseWMaxMs := c.Endpoint.WMaxMs
		if ae, ok := d.Policy.(arbiter.AdaptiveEndpoint); ok && ae.WMaxSamples() > 0 {
			baseWMaxMs = int(math.Round(clock.SamplesToMs(ae.WMaxSamples())))
		}
		bcfg := barge.Config()
		adaptive = arbiter.NewSessionAdapter(baseWMaxMs, bcfg.DLongMs, bcfg.BCThreshold)
	}
	sCtx, sCancel := context.WithCancel(context.Background())
	return &Session{
		d:                d,
		ctx:              sCtx,
		cancel:           sCancel,
		tTrigger:         clock.MsToSamples(int64(c.Endpoint.TTriggerMs)),
		noSpeech:         clock.MsToSamples(int64(c.Endpoint.NoSpeechTimeoutMs)),
		routeDur:         time.Duration(c.Providers.MockRouteMs) * time.Millisecond,
		maxHistory:       mh,
		maxToolRounds:    resolveMaxToolRounds(d.MaxToolRounds),
		echoGuardSamples: clock.MsToSamples(int64(egMs)),
		chunkCfg:         d.ChunkerCfg,
		lang:             d.Language,
		bargeState: bargeState{
			barge:            barge,
			adaptive:         adaptive,
			fadeOutMs:        10,
			clientBufSamples: clock.MsToSamples(50),
		},
		genState: newGenState(d.ChunkerCfg),
	}
}

// SetLanguage updates the active conversation language for subsequent LLM turns.
func (s *Session) SetLanguage(lang string) {
	s.mu.Lock()
	s.lang = lang
	s.detectedLang = ""
	s.mu.Unlock()
}

// updateDetectedLanguageLocked tracks per-turn language from ASR metadata,
// cross-checked against the actual Unicode script of text so an inaccurate ASR
// language tag (e.g. "zh" on 100% Latin English text) never locks the wrong language.
func (s *Session) updateDetectedLanguageLocked(asrLang, text string) {
	if resolved := lang.ResolveTurnLanguage(asrLang, text); resolved != "" {
		s.detectedLang = resolved
		return
	}
	// Clear a stale detected language when the new transcript's script
	// contradicts it (e.g. a transient non-Latin interim hallucination like
	// Arabic "هلو" followed by Latin "Hello." without an explicit ASR tag).
	if s.detectedLang != "" && lang.ResolveTurnLanguage(s.detectedLang, text) == "" {
		s.detectedLang = ""
	}
}

// effectiveLanguageLocked returns the most specific active language for the
// current turn (per-turn detected language when available, otherwise session default).
func (s *Session) effectiveLanguageLocked() string {
	if s.detectedLang != "" {
		return s.detectedLang
	}
	return s.lang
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

func (s *Session) notifyTextDelta(role, delta string) {
	if s.d.OnTextDelta != nil {
		s.d.OnTextDelta(role, delta)
	}
}

func (s *Session) applyAdaptiveLocked(adj arbiter.AdaptiveAdjustment, ok bool) {
	if !ok {
		return
	}
	switch adj.Target {
	case "endpoint":
		if ae, has := s.d.Policy.(arbiter.AdaptiveEndpoint); has && adj.WMaxMs > 0 {
			ae.SetWMaxSamples(clock.MsToSamples(int64(adj.WMaxMs)))
		}
		if s.d.Log != nil {
			s.d.Log.LogAttrs(s.ctx, slog.LevelInfo, "adaptive_tuned",
				slog.String("target", adj.Target),
				slog.String("reason", adj.Reason),
				slog.Int("w_max_ms", adj.WMaxMs),
			)
		}
	case "barge_in":
		if s.barge != nil {
			s.barge.SetAdaptiveTuning(adj.DLongMs, adj.BCThreshold)
		}
		if s.d.Log != nil {
			s.d.Log.LogAttrs(s.ctx, slog.LevelInfo, "adaptive_tuned",
				slog.String("target", adj.Target),
				slog.String("reason", adj.Reason),
				slog.Int("d_long_ms", adj.DLongMs),
				slog.Float64("bc_threshold", adj.BCThreshold),
			)
		}
	}
}

func (s *Session) updatePolicyTextLocked() {
	if ta, ok := s.d.Policy.(arbiter.TextAware); ok {
		ta.OnText(s.peekUserTextLocked())
	}
}

func (s *Session) policySignalsLocked() (arbiter.SignalSnapshot, bool) {
	obs, ok := s.d.Policy.(arbiter.SignalObserver)
	if !ok {
		return arbiter.SignalSnapshot{}, false
	}
	return obs.Signals(), true
}

func attachPolicySignals(payload map[string]any, sig arbiter.SignalSnapshot, ok bool) {
	if !ok {
		return
	}
	if sig.TurnKind != "" {
		payload["turn_kind"] = sig.TurnKind
	}
	if sig.DigitMode {
		payload["digit_mode"] = true
	}
	if sig.WindowSamples > 0 {
		payload["window_ms"] = round1(clock.SamplesToMs(sig.WindowSamples))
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
	now := s.now()
	s.turnOpenedAt = now
	if s.barge != nil {
		s.barge.OnSessionStart(now)
	}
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
	st := s.m.State()
	return st == state.Speaking || st == state.InterruptPending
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
	if s.cancel != nil {
		s.cancel()
	}
	s.cancelPredictionLocked()
	s.cancelPrefetchLocked()
	s.cancelBackchannelLocked()
	s.stopFillerTimerLocked()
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
