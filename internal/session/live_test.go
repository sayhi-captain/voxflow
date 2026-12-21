package session

import (
	"bytes"
	"context"
	"errors"
	"log/slog"
	"reflect"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/sayhi-captain/voxflow/internal/arbiter"
	"github.com/sayhi-captain/voxflow/internal/clock"
	"github.com/sayhi-captain/voxflow/internal/experiment"
	"github.com/sayhi-captain/voxflow/internal/provider"
	"github.com/sayhi-captain/voxflow/internal/state"
	"github.com/sayhi-captain/voxflow/internal/telemetry"
)

// ---- scripted fakes --------------------------------------------------------

type fakeLLM struct {
	mu   sync.Mutex
	reqs []provider.LLMRequest
	sink func(provider.LLMChunk)
	ctx  context.Context
}

func (f *fakeLLM) Generate(ctx context.Context, req provider.LLMRequest, sink func(provider.LLMChunk)) error {
	f.mu.Lock()
	f.reqs, f.sink, f.ctx = append(f.reqs, req), sink, ctx
	f.mu.Unlock()
	return nil
}

func (f *fakeLLM) calls() int { f.mu.Lock(); defer f.mu.Unlock(); return len(f.reqs) }
func (f *fakeLLM) last() provider.LLMRequest {
	f.mu.Lock()
	defer f.mu.Unlock()
	return f.reqs[len(f.reqs)-1]
}

type push struct {
	text string
	last bool
}

type fakeSTTS struct {
	mu      sync.Mutex
	opens   int
	pushes  []push
	sink    func(provider.TTSAudio)
	ctx     context.Context
	openErr error
	pushErr error
}

type fakeIn struct{ f *fakeSTTS }

func (f *fakeSTTS) Open(ctx context.Context, _ provider.TTSRequest, sink func(provider.TTSAudio)) (provider.TTSInput, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	if f.openErr != nil {
		return nil, f.openErr
	}
	f.opens++
	f.sink, f.ctx = sink, ctx
	return &fakeIn{f}, nil
}

func (in *fakeIn) Push(text string, last bool) error {
	in.f.mu.Lock()
	defer in.f.mu.Unlock()
	if in.f.pushErr != nil {
		return in.f.pushErr
	}
	in.f.pushes = append(in.f.pushes, push{text, last})
	return nil
}

func (f *fakeSTTS) texts() []push {
	f.mu.Lock()
	defer f.mu.Unlock()
	return append([]push(nil), f.pushes...)
}

type liveRig struct {
	*rig
	llm    *fakeLLM
	tts    *fakeSTTS
	frames [][]int16
	texts  [][2]string
}

func newLiveRig(t *testing.T) *liveRig {
	t.Helper()
	cfg := experiment.Default()
	cfg.Providers.MockRouteMs = 0
	if err := cfg.Validate(); err != nil {
		t.Fatal(err)
	}
	clk := clock.NewVirtual()
	tl := telemetry.NewTimeline()
	lr := &liveRig{llm: &fakeLLM{}, tts: &fakeSTTS{}}
	s := New(Deps{
		ID: 1, Clock: clk, Cfg: cfg,
		Policy: arbiter.NewFixed(clock.MsToSamples(int64(cfg.Endpoint.FixedSilenceMs))),
		LLM:    lr.llm, STTS: lr.tts, System: "be brief", RequireText: true,
		Out: func(f []int16) {
			lr.frames = append(lr.frames, append([]int16(nil), f...))
		},
		OnText: func(role, text string) { lr.texts = append(lr.texts, [2]string{role, text}) },
		Rec:    tl,
	})
	s.Start(nil)
	lr.rig = &rig{clk: clk, tl: tl, s: s, cfg: cfg}
	return lr
}

func pcm(n int, v int16) []int16 {
	p := make([]int16, n)
	for i := range p {
		p[i] = v
	}
	return p
}

// speakAndCommit feeds speech [0,16000) with the given final transcript and
// runs until the commit and route have fired.
func (lr *liveRig) speakAndCommit(text string) {
	lr.speechStart(0)
	lr.s.OnASR(provider.ASRResult{Text: text[:len(text)/2]})
	lr.s.OnASR(provider.ASRResult{Text: text, Final: true})
	lr.speechEnd(16000)
	lr.run(16000 + 8000 + 3*blk)
}

func (lr *liveRig) pump(n int) {
	for i := 0; i < n; i++ {
		lr.s.PumpFrame()
	}
}

// ---- tests -----------------------------------------------------------------

func TestLiveTurnEndToEnd(t *testing.T) {
	lr := newLiveRig(t)
	lr.speakAndCommit("hello there")

	if lr.llm.calls() != 1 {
		t.Fatalf("LLM calls = %d, want 1", lr.llm.calls())
	}
	req := lr.llm.last()
	if req.System != "be brief" || len(req.History) != 1 ||
		!reflect.DeepEqual(req.History[0], provider.Message{Role: "user", Content: "hello there"}) || req.UserText != "hello there" {
		t.Fatalf("LLM request = %+v", req)
	}
	if len(lr.texts) != 1 || lr.texts[0] != [2]string{"user", "hello there"} {
		t.Fatalf("texts = %v", lr.texts)
	}

	// LLM streams in awkward deltas; TTS must receive whole sentences.
	lr.llm.sink(provider.LLMChunk{Text: "Sure thing. How can I "})
	lr.llm.sink(provider.LLMChunk{Text: "help you?"})
	lr.llm.sink(provider.LLMChunk{Final: true})
	got := lr.tts.texts()
	want := []push{{"Sure thing.", false}, {"How can I help you?", false}, {"", true}}
	if len(got) != len(want) {
		t.Fatalf("pushes = %v, want %v", got, want)
	}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("push %d = %v, want %v", i, got[i], want[i])
		}
	}
	if lr.tts.opens != 1 {
		t.Fatalf("TTS contexts opened = %d, want 1 (one continuing context)", lr.tts.opens)
	}
	if _, ok := lr.first(telemetry.LLMFirstToken); !ok {
		t.Fatal("no LLMFirstToken")
	}

	// Nothing is audible until audio arrives.
	lr.pump(2)
	if len(lr.frames) != 0 || lr.s.Stats().State != state.Thinking {
		t.Fatalf("frames=%d state=%s before any TTS audio", len(lr.frames), lr.s.Stats().State)
	}

	lr.tts.sink(provider.TTSAudio{First: true, PCM: pcm(100, 7)})
	lr.pump(1) // 100 < 320 and stream not finished: wait rather than send a short frame
	if len(lr.frames) != 0 {
		t.Fatal("sent a partial frame before the stream finished")
	}
	lr.tts.sink(provider.TTSAudio{PCM: pcm(860, 7)}) // total 960 = 3 frames
	lr.tts.sink(provider.TTSAudio{Final: true})
	lr.pump(3)
	if len(lr.frames) != 3 || len(lr.frames[0]) != 320 || lr.frames[2][319] != 7 {
		t.Fatalf("frames = %d", len(lr.frames))
	}
	if lr.s.Stats().State != state.Speaking {
		t.Fatalf("state = %s, want Speaking", lr.s.Stats().State)
	}
	if n := telemetry.Count(lr.tl.Events(), telemetry.TTSFirstAudio); n != 1 {
		t.Fatalf("TTSFirstAudio events = %d, want exactly 1", n)
	}

	lr.pump(1) // drained + stream done => reply complete
	if st := lr.s.Stats(); st.State != state.Listening || st.Turn != 2 {
		t.Fatalf("after reply: %+v", st)
	}
	if len(lr.texts) != 2 || lr.texts[1] != [2]string{"agent", "Sure thing. How can I help you?"} {
		t.Fatalf("texts = %v", lr.texts)
	}
	lr.pump(5)
	if len(lr.frames) != 3 {
		t.Fatalf("frames emitted after completion: %d", len(lr.frames))
	}
}

func TestSecondTurnCarriesHistory(t *testing.T) {
	lr := newLiveRig(t)
	lr.speakAndCommit("first question")
	lr.llm.sink(provider.LLMChunk{Text: "First answer here.", Final: true})
	lr.tts.sink(provider.TTSAudio{First: true, PCM: pcm(320, 1), Final: true})
	lr.pump(2) // 1 frame + completion

	// Second user turn.
	start := lr.now + 4*blk
	lr.speechStart(start)
	lr.s.OnASR(provider.ASRResult{Text: "and another one", Final: true})
	lr.speechEnd(start + 16000)
	lr.run(start + 16000 + 8000 + 3*blk)

	if lr.llm.calls() != 2 {
		t.Fatalf("LLM calls = %d", lr.llm.calls())
	}
	h := lr.llm.last().History
	want := []provider.Message{
		{Role: "user", Content: "first question"},
		{Role: "assistant", Content: "First answer here."},
		{Role: "user", Content: "and another one"},
	}
	if !reflect.DeepEqual(h, want) {
		t.Fatalf("history = %+v", h)
	}
}

func TestEmptyTranscriptIsDiscardedNotAnswered(t *testing.T) {
	lr := newLiveRig(t)
	lr.speechStart(0) // e.g. a cough: VAD fires, ASR returns nothing
	lr.speechEnd(8000)
	lr.run(8000 + 8000 + 3*blk)
	if lr.llm.calls() != 0 {
		t.Fatal("LLM called for an empty transcript")
	}
	if _, ok := lr.first(telemetry.TurnCommitted); ok {
		t.Fatal("empty turn committed")
	}
	ev, ok := lr.first(telemetry.TurnEvaluated)
	if !ok || ev.Payload["discarded"] != "empty_transcript" {
		t.Fatalf("no discard event: %+v", ev)
	}
	if lr.s.Stats().State != state.Listening {
		t.Fatalf("state = %s, want Listening", lr.s.Stats().State)
	}
	// A real utterance afterwards still works.
	start := lr.now + 4*blk
	lr.speechStart(start)
	lr.s.OnASR(provider.ASRResult{Text: "real words", Final: true})
	lr.speechEnd(start + 8000)
	lr.run(start + 8000 + 8000 + 3*blk)
	if lr.llm.calls() != 1 {
		t.Fatalf("LLM calls = %d after the real utterance", lr.llm.calls())
	}
}

func TestNoSpeechTimeoutDoesNotGenerateInLiveMode(t *testing.T) {
	lr := newLiveRig(t)
	lr.run(clock.MsToSamples(10000) + 3*blk)
	if _, ok := lr.first(telemetry.UserSilenceTimeout); !ok {
		t.Fatal("no UserSilenceTimeout event")
	}
	if lr.llm.calls() != 0 || lr.s.Stats().State != state.Listening {
		t.Fatalf("calls=%d state=%s", lr.llm.calls(), lr.s.Stats().State)
	}
}

func TestLateContinuationMergesTranscriptAndHistory(t *testing.T) {
	lr := newLiveRig(t)
	lr.speakAndCommit("my number is")
	if lr.llm.calls() != 1 {
		t.Fatalf("calls = %d", lr.llm.calls())
	}
	ctx := lr.llm.ctx

	// LLM has not produced audio yet; VAD fires first, which alone must not
	// cancel until ASR confirms actual speech.
	resume := lr.now + blk
	lr.speechStart(resume)
	if ctx.Err() != nil {
		t.Fatal("LLM/TTS context cancelled on raw VAD onset before ASR confirmed speech")
	}
	lr.s.OnASR(provider.ASRResult{Text: "five five five one two", Final: true})
	if ctx.Err() == nil {
		t.Fatal("LLM/TTS context not cancelled once ASR confirmed late continuation")
	}
	if st := lr.s.Stats(); st.State != state.Listening || st.Turn != 1 {
		t.Fatalf("stats = %+v, want Listening on SAME turn", st)
	}
	lr.speechEnd(resume + 8000)
	lr.run(resume + 8000 + 8000 + 3*blk)

	if lr.llm.calls() != 2 {
		t.Fatalf("calls = %d, want a fresh generation", lr.llm.calls())
	}
	req := lr.llm.last()
	if req.UserText != "my number is five five five one two" {
		t.Fatalf("merged text = %q", req.UserText)
	}
	if len(req.History) != 1 || req.History[0].Content != req.UserText {
		t.Fatalf("history = %+v (the superseded user message must be replaced, not duplicated)", req.History)
	}
}

func TestNoiseDuringThinkingDoesNotCancelOrRecommit(t *testing.T) {
	lr := newLiveRig(t)
	lr.speakAndCommit("hello")
	if lr.llm.calls() != 1 {
		t.Fatalf("calls = %d", lr.llm.calls())
	}
	ctx := lr.llm.ctx

	// Multiple short VAD noise bursts with zero ASR output while Thinking
	// must neither cancel the in-flight LLM nor trigger s.carry re-commits.
	for i := 0; i < 3; i++ {
		start := lr.now + 2*blk
		lr.speechStart(start)
		lr.speechEnd(start + 3*blk) // 96 ms noise burst
		lr.run(lr.now + 10000)      // > 500 ms silence
	}
	if ctx.Err() != nil {
		t.Fatal("noise burst cancelled in-flight LLM")
	}
	if got := telemetry.Count(lr.tl.Events(), telemetry.TTSCancelled); got != 0 {
		t.Fatalf("TTSCancelled = %d, want 0", got)
	}
	if lr.llm.calls() != 1 {
		t.Fatalf("LLM calls = %d, want 1", lr.llm.calls())
	}
	if lr.s.Stats().State != state.Thinking {
		t.Fatalf("state = %s, want Thinking", lr.s.Stats().State)
	}

	// The original generation finishes and plays out normally.
	lr.llm.sink(provider.LLMChunk{Text: "Hi there.", Final: true})
	lr.tts.sink(provider.TTSAudio{First: true, PCM: pcm(320, 5), Final: true})
	lr.pump(2)
	if st := lr.s.Stats(); st.State != state.Listening || st.Turn != 2 {
		t.Fatalf("after reply: %+v, want Listening turn 2", st)
	}
	// Stale noise pendingEnd must not trigger a phantom follow-up commit.
	lr.run(lr.now + 10000)
	if lr.llm.calls() != 1 {
		t.Fatalf("LLM calls after reply = %d, want 1", lr.llm.calls())
	}
}

func TestLLMErrorBeforeAudioAbandonsTurn(t *testing.T) {
	lr := newLiveRig(t)
	lr.speakAndCommit("what time is it")
	lr.llm.sink(provider.LLMChunk{Err: errors.New("429 rate limited")})

	ev, ok := lr.first(telemetry.InferenceDegraded)
	if !ok || ev.Payload["component"] != "llm" {
		t.Fatalf("no InferenceDegraded for llm: %+v", ev)
	}
	if lr.s.Stats().State != state.Listening {
		t.Fatalf("state = %s, want Listening", lr.s.Stats().State)
	}
	// The failed turn must not poison the next request's history.
	start := lr.now + 4*blk
	lr.speechStart(start)
	lr.s.OnASR(provider.ASRResult{Text: "hello again", Final: true})
	lr.speechEnd(start + 8000)
	lr.run(start + 8000 + 8000 + 3*blk)
	if h := lr.llm.last().History; len(h) != 1 || h[0].Content != "hello again" {
		t.Fatalf("history after failure = %+v", h)
	}
}

func TestTTSOpenAndEmptyReplyAndNoAudioFailuresRecover(t *testing.T) {
	t.Run("open error", func(t *testing.T) {
		lr := newLiveRig(t)
		lr.tts.openErr = errors.New("dial refused")
		lr.speakAndCommit("hi")
		lr.llm.sink(provider.LLMChunk{Text: "Hello there, friend.", Final: true})
		if ev, ok := lr.first(telemetry.InferenceDegraded); !ok || ev.Payload["component"] != "tts" {
			t.Fatalf("event = %+v ok=%v", ev, ok)
		}
		if lr.s.Stats().State != state.Listening {
			t.Fatal("did not recover to Listening")
		}
	})
	t.Run("empty llm reply", func(t *testing.T) {
		lr := newLiveRig(t)
		lr.speakAndCommit("hi")
		lr.llm.sink(provider.LLMChunk{Final: true})
		if _, ok := lr.first(telemetry.InferenceDegraded); !ok || lr.s.Stats().State != state.Listening {
			t.Fatalf("ok=%v state=%s", ok, lr.s.Stats().State)
		}
	})
	t.Run("tts finished with no audio", func(t *testing.T) {
		lr := newLiveRig(t)
		lr.speakAndCommit("hi")
		lr.llm.sink(provider.LLMChunk{Text: "Okay then, sure.", Final: true})
		lr.tts.sink(provider.TTSAudio{Final: true})
		lr.pump(1)
		if _, ok := lr.first(telemetry.InferenceDegraded); !ok || lr.s.Stats().State != state.Listening {
			t.Fatalf("ok=%v state=%s", ok, lr.s.Stats().State)
		}
	})
}

func TestTTSErrorMidReplyLetsQueuedAudioFinish(t *testing.T) {
	lr := newLiveRig(t)
	lr.speakAndCommit("hi")
	lr.llm.sink(provider.LLMChunk{Text: "A fairly long answer. And more to say.", Final: true})
	lr.tts.sink(provider.TTSAudio{First: true, PCM: pcm(640, 3)})
	lr.pump(1)
	if lr.s.Stats().State != state.Speaking {
		t.Fatalf("state = %s", lr.s.Stats().State)
	}
	lr.tts.sink(provider.TTSAudio{Final: true, Err: errors.New("connection lost")})
	lr.pump(3) // remaining queued frame, then completion
	if len(lr.frames) != 2 {
		t.Fatalf("frames = %d, want the 2 already-synthesized frames", len(lr.frames))
	}
	if st := lr.s.Stats(); st.State != state.Listening {
		t.Fatalf("state = %s, want Listening after the queue drained", st.State)
	}
	if _, ok := lr.first(telemetry.InferenceDegraded); !ok {
		t.Fatal("degradation not reported")
	}
}

func TestASRIsIgnoredWhileAgentSpeaks(t *testing.T) {
	lr := newLiveRig(t)
	lr.speakAndCommit("hi")
	lr.llm.sink(provider.LLMChunk{Text: "Hello to you.", Final: true})
	lr.tts.sink(provider.TTSAudio{First: true, PCM: pcm(640, 3), Final: true})
	lr.pump(1)
	if lr.s.Stats().State != state.Speaking {
		t.Fatal("not speaking")
	}
	// Echo of the agent's own voice transcribed by ASR must not leak into the next turn.
	lr.s.OnASR(provider.ASRResult{Text: "hello to you", Final: true})
	lr.pump(3)
	if lr.s.Stats().State != state.Listening {
		t.Fatal("reply did not complete")
	}
	lr.run(lr.now + 8000 + 8000)
	if lr.llm.calls() != 1 {
		t.Fatalf("LLM calls = %d; agent echo became a user turn", lr.llm.calls())
	}
}

func TestCloseCancelsLiveGeneration(t *testing.T) {
	lr := newLiveRig(t)
	lr.speakAndCommit("hi")
	ctx := lr.llm.ctx
	lr.s.Close()
	if ctx.Err() == nil {
		t.Fatal("generation context not cancelled on hangup")
	}
	lr.llm.sink(provider.LLMChunk{Text: "late text.", Final: true})
	lr.pump(2)
	if lr.tts.opens != 0 || len(lr.frames) != 0 {
		t.Fatal("work happened after hangup")
	}
}

func TestAgentAutoHangupStripsMarkerAcrossDeltas(t *testing.T) {
	lr := newLiveRig(t)
	var reasons []string
	lr.s.d.OnHangup = func(r string) { reasons = append(reasons, r) }

	lr.speakAndCommit("goodbye")
	// Split [[END_CALL]] across awkward deltas.
	lr.llm.sink(provider.LLMChunk{Text: "Take care, goodbye! [[END_"})
	lr.llm.sink(provider.LLMChunk{Text: "CALL]]"})
	lr.llm.sink(provider.LLMChunk{Final: true})

	for _, p := range lr.tts.texts() {
		if p.text != "" && (p.text == "[[END_CALL]]" || p.text[len(p.text)-1] == '[' || p.text[len(p.text)-1] == ']') {
			t.Fatalf("marker leaked to TTS: %q", p.text)
		}
	}
	if len(reasons) != 0 {
		t.Fatalf("hung up before farewell audio played: %v", reasons)
	}
	lr.tts.sink(provider.TTSAudio{First: true, PCM: pcm(320, 4), Final: true})
	lr.pump(2) // 1 audio frame + completion
	if len(reasons) != 1 || reasons[0] != "agent_hangup" {
		t.Fatalf("hangup reasons = %v, want [agent_hangup]", reasons)
	}
	if len(lr.texts) != 2 || lr.texts[1][1] != "Take care, goodbye!" {
		t.Fatalf("transcript leaked marker: %+v", lr.texts)
	}
}

func TestStripHallucinatedInterruptedMarker(t *testing.T) {
	lr := newLiveRig(t)
	lr.speakAndCommit("hello")
	lr.llm.sink(provider.LLMChunk{Text: "That sounds lovely! [inter"})
	lr.llm.sink(provider.LLMChunk{Text: "rupted]"})
	lr.llm.sink(provider.LLMChunk{Final: true})

	for _, p := range lr.tts.texts() {
		if strings.Contains(p.text, "[interrupted]") || strings.Contains(p.text, "[inter") {
			t.Fatalf("interrupted marker leaked to TTS: %q", p.text)
		}
	}
	lr.tts.sink(provider.TTSAudio{First: true, PCM: pcm(320, 4), Final: true})
	lr.pump(2)
	if len(lr.texts) != 2 || lr.texts[1][1] != "That sounds lovely!" {
		t.Fatalf("transcript leaked interrupted marker: %+v", lr.texts)
	}
}

func TestPartialASRGraceWaitsForFinalAndCommitsImmediately(t *testing.T) {
	lr := newLiveRig(t)
	lr.speechStart(0)
	lr.s.OnASR(provider.ASRResult{Text: "Yeah. Something about", Final: false})
	lr.speechEnd(16000)

	// Advance past the 500 ms fixed silence threshold while ASR is still partial.
	lr.run(16000 + clock.MsToSamples(550))
	if st := lr.s.Stats().State; st != state.EvaluatingEOU {
		t.Fatalf("expected session to hold in EvaluatingEOU while partial ASR is pending, got %s", st)
	}

	// Trailing ASRFinal arrives 96 ms later: should commit immediately with full text.
	lr.run(lr.now + clock.MsToSamples(96))
	lr.s.OnASR(provider.ASRResult{Text: "Yeah. Something about free diving.", Final: true})
	if st := lr.s.Stats().State; st != state.Thinking {
		t.Fatalf("expected immediate commit to Thinking on ASRFinal, got %s", st)
	}
	if len(lr.texts) != 1 || lr.texts[0][1] != "Yeah. Something about free diving." {
		t.Fatalf("committed user text = %+v, want full final transcript", lr.texts)
	}
}

func TestPartialASRGraceTimesOutAndCommits(t *testing.T) {
	lr := newLiveRig(t)
	lr.speechStart(0)
	lr.s.OnASR(provider.ASRResult{Text: "Yeah. Something about", Final: false})
	lr.speechEnd(16000)

	// Advance past silence threshold + 450 ms grace window without ASRFinal.
	lr.run(16000 + clock.MsToSamples(1050))
	if st := lr.s.Stats().State; st != state.Thinking {
		t.Fatalf("expected commit after partial grace timeout, got %s", st)
	}
	if len(lr.texts) != 1 || lr.texts[0][1] != "Yeah. Something about" {
		t.Fatalf("committed user text = %+v, want partial fallback", lr.texts)
	}
}

func TestSilenceTimeoutAutoHangup(t *testing.T) {
	lr := newLiveRig(t)
	lr.s.d.MaxSilenceTimeouts = 2
	var reasons []string
	lr.s.d.OnHangup = func(r string) { reasons = append(reasons, r) }

	// First 10s silence window: warns via event, does not hang up yet.
	lr.run(clock.MsToSamples(10000) + 3*blk)
	if len(reasons) != 0 {
		t.Fatalf("hung up too early: %v", reasons)
	}
	// Second 10s silence window: triggers auto hangup.
	lr.run(lr.now + clock.MsToSamples(10000) + 3*blk)
	if len(reasons) != 1 || reasons[0] != "silence_timeout" {
		t.Fatalf("hangup reasons = %v, want [silence_timeout]", reasons)
	}
}

func TestDelayedEchoAfterTTSCompletedIsIgnored(t *testing.T) {
	lr := newLiveRig(t)
	lr.speakAndCommit("hi")
	lr.llm.sink(provider.LLMChunk{Text: "Hello there.", Final: true})
	lr.tts.sink(provider.TTSAudio{First: true, PCM: pcm(320, 3), Final: true})
	lr.pump(2)
	if lr.s.Stats().State != state.Listening {
		t.Fatal("expected Listening after TTSCompleted")
	}
	// Trailing echo 520ms after TTSCompleted with no VADSpeechStart must be dropped.
	lr.run(lr.now + clock.MsToSamples(520))
	lr.s.OnASR(provider.ASRResult{Text: "hello there", Final: true})
	// Stray interim even after the 700ms guard with no VADSpeechStart must be dropped.
	lr.run(lr.now + clock.MsToSamples(500))
	lr.s.OnASR(provider.ASRResult{Text: "stray ghost", Final: false})
	lr.run(lr.now + clock.MsToSamples(1000))
	if got := telemetry.Count(lr.tl.Events(), telemetry.ASRFinal); got != 1 {
		t.Fatalf("ASRFinal count = %d, want 1 (post-playback echo should be dropped)", got)
	}
	if got := telemetry.Count(lr.tl.Events(), telemetry.ASRPartial); got != 1 {
		t.Fatalf("ASRPartial count = %d, want 1 (stray interim without speech should be dropped)", got)
	}
	if got := telemetry.Count(lr.tl.Events(), telemetry.TurnEvaluated); got != 0 {
		t.Fatalf("unexpected TurnEvaluated count = %d", got)
	}
}

func TestLateContinuationAfterSpeechEndWaitsForSilenceWindow(t *testing.T) {
	lr := newLiveRig(t)
	lr.speakAndCommit("Ok. Kind")
	if lr.llm.calls() != 1 {
		t.Fatalf("calls = %d, want 1", lr.llm.calls())
	}

	// User speaks and stops while still in Thinking; >500ms passes before ASR arrives.
	resume := lr.now + blk
	lr.speechStart(resume)
	lr.speechEnd(resume + 3200)
	lr.run(resume + 3200 + clock.MsToSamples(550))

	// ASR partial arrives and cancels gen 1.
	lr.s.OnASR(provider.ASRResult{Text: "Japanese", Final: false})
	if lr.s.Stats().State != state.Listening {
		t.Fatalf("state = %s, want Listening", lr.s.Stats().State)
	}

	// One tick later must NOT immediately commit before Finalize/final arrives.
	lr.run(lr.now + blk)
	if lr.llm.calls() != 1 {
		t.Fatalf("committed immediately on partial after late_continuation: calls=%d", lr.llm.calls())
	}

	// Final transcript arrives before the re-armed silence window expires.
	lr.s.OnASR(provider.ASRResult{Text: "Japanese?", Final: true})
	lr.run(lr.now + clock.MsToSamples(500) + 3*blk)
	if lr.llm.calls() != 2 {
		t.Fatalf("calls = %d, want 2", lr.llm.calls())
	}
	if got := lr.llm.last().UserText; got != "Ok. Kind Japanese?" {
		t.Fatalf("merged text = %q, want %q", got, "Ok. Kind Japanese?")
	}
}

func TestStructuredLogsAndFirstSentenceTTSSplit(t *testing.T) {
	var buf bytes.Buffer
	callLog := slog.New(slog.NewTextHandler(&buf, &slog.HandlerOptions{Level: slog.LevelDebug})).
		With(slog.Int64("call_id", 42))

	lr := newLiveRig(t)
	lr.s.d.Log = callLog

	lr.speakAndCommit("hello there")
	// Advance 100ms before first LLM token, then 200ms before sentence end, then 150ms before TTS audio.
	lr.clk.Advance(100 * time.Millisecond)
	lr.llm.sink(provider.LLMChunk{Text: "Sure thing", ReasoningDur: 25 * time.Millisecond})
	lr.clk.Advance(200 * time.Millisecond)
	lr.llm.sink(provider.LLMChunk{Text: ". How are you?", Final: true})
	lr.clk.Advance(150 * time.Millisecond)
	lr.tts.sink(provider.TTSAudio{First: true, PCM: pcm(320, 7), Final: true})
	lr.pump(2)

	ev, ok := lr.first(telemetry.TTSRequestSent)
	if !ok {
		t.Fatal("missing TTSRequestSent event")
	}
	if v, _ := ev.Payload["s4_first_sentence_ms"].(float64); v < 199 || v > 201 {
		t.Fatalf("s4_first_sentence_ms = %v, want ~200", v)
	}
	fa, ok := lr.first(telemetry.TTSFirstAudio)
	if !ok {
		t.Fatal("missing TTSFirstAudio event")
	}
	if v, _ := fa.Payload["s5_tts_ttfb_ms"].(float64); v < 149 || v > 151 {
		t.Fatalf("s5_tts_ttfb_ms = %v, want ~150", v)
	}

	out := buf.String()
	for _, want := range []string{
		"call_id=42",
		"msg=vad_speech_end",
		"msg=turn_committed",
		"msg=tts_request_sent",
		"msg=tts_first_audio",
		"msg=turn_summary",
		"llm_reasoning_ms=25",
	} {
		if !strings.Contains(out, want) {
			t.Errorf("missing %q in structured logs:\n%s", want, out)
		}
	}
}

func TestASRFinalWithoutVADStillCommitsTurn(t *testing.T) {
	lr := newLiveRig(t)
	// First utterance discarded because ASR was late.
	lr.speechStart(0)
	lr.speechEnd(8000)
	lr.run(8000 + 8000 + 3*blk)
	if lr.llm.calls() != 0 {
		t.Fatalf("expected empty turn discard, got %d calls", lr.llm.calls())
	}

	// Late ASRFinal arrives while Listening with no new VAD onset.
	lr.s.OnASR(provider.ASRResult{Text: "hello can you hear me", Final: true})
	lr.run(lr.now + clock.MsToSamples(500) + 4*blk)
	if lr.llm.calls() != 1 {
		t.Fatalf("LLM calls = %d, want 1 (ASRFinal must arm endpointing)", lr.llm.calls())
	}
	if got := lr.llm.last().UserText; got != "hello can you hear me" {
		t.Fatalf("UserText = %q", got)
	}
}

func TestSileroVADDropsSilenceHallucinationASRFinal(t *testing.T) {
	lr := newLiveRig(t)
	lr.s.d.Caps.VAD = "silero"

	// Before any VAD speech has occurred, an ASRFinal hallucination ("Thank you.")
	// must be dropped rather than triggering a phantom turn commit.
	lr.run(clock.MsToSamples(1500))
	lr.s.OnASR(provider.ASRResult{Text: "Thank you.", Final: true, Confidence: 0.4})
	lr.run(lr.now + clock.MsToSamples(1000))
	if lr.llm.calls() != 0 {
		t.Fatalf("LLM calls = %d, want 0 (phantom silence hallucination must be ignored)", lr.llm.calls())
	}

	// Once real speech is detected by Silero VAD, the first user sentence commits cleanly
	// without the hallucinated "Thank you." prepended.
	start := lr.now + 2*blk
	lr.speechStart(start)
	lr.s.OnASR(provider.ASRResult{Text: "Hello nice to meet you", Final: true, Confidence: 0.95})
	lr.speechEnd(start + 8000)
	lr.run(start + 8000 + 8000 + 3*blk)
	if lr.llm.calls() != 1 {
		t.Fatalf("LLM calls = %d, want 1", lr.llm.calls())
	}
	if got := lr.llm.last().UserText; got != "Hello nice to meet you" {
		t.Fatalf("UserText = %q, want %q", got, "Hello nice to meet you")
	}
}
