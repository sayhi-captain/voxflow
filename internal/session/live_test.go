package session

import (
	"context"
	"errors"
	"sync"
	"testing"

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
		req.History[0] != (provider.Message{Role: "user", Content: "hello there"}) || req.UserText != "hello there" {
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
	if len(h) != 3 || h[0] != want[0] || h[1] != want[1] || h[2] != want[2] {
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

	// LLM has not produced audio yet; the user keeps talking.
	resume := lr.now + blk
	lr.speechStart(resume)
	if ctx.Err() == nil {
		t.Fatal("LLM/TTS context not cancelled on late continuation")
	}
	if st := lr.s.Stats(); st.State != state.Listening || st.Turn != 1 {
		t.Fatalf("stats = %+v, want Listening on SAME turn", st)
	}
	lr.s.OnASR(provider.ASRResult{Text: "five five five one two", Final: true})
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
