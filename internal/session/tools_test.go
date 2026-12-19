package session

import (
	"bytes"
	"context"
	"encoding/json"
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
	"github.com/sayhi-captain/voxflow/internal/vad"
)

type funcToolExecutor struct {
	fn func(ctx context.Context, call provider.ToolCall) (string, error)
}

func (f funcToolExecutor) Execute(ctx context.Context, call provider.ToolCall) (string, error) {
	return f.fn(ctx, call)
}

type syncedBuf struct {
	mu  sync.Mutex
	buf bytes.Buffer
}

func (b *syncedBuf) Write(p []byte) (int, error) {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.buf.Write(p)
}

func (b *syncedBuf) String() string {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.buf.String()
}

type toolTestLLM struct {
	mu     sync.Mutex
	reqs   []provider.LLMRequest
	sinks  []func(provider.LLMChunk)
	notify chan int
}

func newToolTestLLM() *toolTestLLM {
	return &toolTestLLM{notify: make(chan int, 16)}
}

func (l *toolTestLLM) Generate(_ context.Context, req provider.LLMRequest, sink func(provider.LLMChunk)) error {
	l.mu.Lock()
	l.reqs = append(l.reqs, req)
	l.sinks = append(l.sinks, sink)
	n := len(l.reqs)
	l.mu.Unlock()
	l.notify <- n
	return nil
}

func (l *toolTestLLM) waitCalls(t *testing.T, want int) {
	t.Helper()
	deadline := time.After(3 * time.Second)
	for {
		l.mu.Lock()
		n := len(l.reqs)
		l.mu.Unlock()
		if n >= want {
			return
		}
		select {
		case <-l.notify:
		case <-deadline:
			t.Fatalf("timed out waiting for %d LLM calls (got %d)", want, n)
		}
	}
}

func (l *toolTestLLM) req(i int) provider.LLMRequest {
	l.mu.Lock()
	defer l.mu.Unlock()
	return l.reqs[i]
}

func (l *toolTestLLM) sink(i int) func(provider.LLMChunk) {
	l.mu.Lock()
	defer l.mu.Unlock()
	return l.sinks[i]
}

func (l *toolTestLLM) calls() int {
	l.mu.Lock()
	defer l.mu.Unlock()
	return len(l.reqs)
}

type toolRig struct {
	clk    *clock.Virtual
	tl     *telemetry.Timeline
	llm    *toolTestLLM
	tts    *fakeSTTS
	s      *Session
	cfg    experiment.Config
	logBuf *syncedBuf
	now    int64
	frames [][]int16
}

func newToolRig(t *testing.T, tools []provider.ToolDef, exec provider.ToolExecutor, maxRounds int) *toolRig {
	t.Helper()
	cfg := experiment.Default()
	cfg.Providers.MockRouteMs = 0
	if err := cfg.Validate(); err != nil {
		t.Fatal(err)
	}

	r := &toolRig{
		clk:    clock.NewVirtual(),
		tl:     telemetry.NewTimeline(),
		llm:    newToolTestLLM(),
		tts:    &fakeSTTS{},
		cfg:    cfg,
		logBuf: &syncedBuf{},
	}
	logger := slog.New(slog.NewTextHandler(r.logBuf, &slog.HandlerOptions{Level: slog.LevelDebug}))
	r.s = New(Deps{
		ID:            1,
		Clock:         r.clk,
		Cfg:           cfg,
		Policy:        arbiter.NewFixed(clock.MsToSamples(int64(cfg.Endpoint.FixedSilenceMs))),
		LLM:           r.llm,
		STTS:          r.tts,
		Rec:           r.tl,
		Log:           logger,
		System:        "be helpful",
		RequireText:   true,
		Tools:         tools,
		ToolExecutor:  exec,
		MaxToolRounds: maxRounds,
		Out: func(frame []int16) {
			cp := make([]int16, len(frame))
			copy(cp, frame)
			r.frames = append(r.frames, cp)
		},
	})
	r.s.Start(nil)
	return r
}

func (r *toolRig) stepTo(target int64) {
	for r.now < target {
		r.now += blk
		r.clk.AdvanceToSamples(r.now)
		r.s.Tick()
	}
}

func (r *toolRig) speakAndCommit(text string) {
	r.s.OnVAD(vad.Result{Event: vad.EventSpeechStart, EventTs: r.now, PtsSamples: r.now})
	r.s.OnASR(provider.ASRResult{Text: text, Final: true})
	endTs := r.now + 16000
	r.stepTo(endTs)
	r.s.OnVAD(vad.Result{Event: vad.EventSpeechEnd, EventTs: endTs, PtsSamples: endTs})
	silenceSamples := clock.MsToSamples(int64(r.cfg.Endpoint.FixedSilenceMs))
	r.stepTo(endTs + silenceSamples + 10*blk)
}

func TestToolCallsExecuteConcurrentlyAndFeedHistoryToNextRound(t *testing.T) {
	tools := []provider.ToolDef{
		{Name: "get_weather", Description: "weather", Parameters: json.RawMessage(`{"type":"object"}`)},
		{Name: "get_time", Description: "time", Parameters: json.RawMessage(`{"type":"object"}`)},
	}

	// Barrier proves both tool calls run concurrently.
	started := make(chan string, 2)
	release := make(chan struct{})
	exec := funcToolExecutor{fn: func(ctx context.Context, call provider.ToolCall) (string, error) {
		started <- call.ID
		select {
		case <-release:
		case <-ctx.Done():
			return "", ctx.Err()
		}
		if call.Name == "get_weather" {
			return `{"temp_c":21}`, nil
		}
		return `{"time":"14:00"}`, nil
	}}

	r := newToolRig(t, tools, exec, 4)
	r.speakAndCommit("weather and time in SF")
	r.llm.waitCalls(t, 1)

	req0 := r.llm.req(0)
	if !reflect.DeepEqual(req0.Tools, tools) {
		t.Fatalf("round 0 tools = %+v, want %+v", req0.Tools, tools)
	}

	calls := []provider.ToolCall{
		{ID: "call_1", Name: "get_weather", Arguments: `{"city":"SF"}`},
		{ID: "call_2", Name: "get_time", Arguments: `{"tz":"PST"}`},
	}
	r.llm.sink(0)(provider.LLMChunk{ToolCalls: calls, Final: true})

	// Both tools must start before either is released.
	for i := 0; i < 2; i++ {
		select {
		case <-started:
		case <-time.After(2 * time.Second):
			t.Fatal("tools did not start concurrently")
		}
	}
	close(release)

	// Wait for follow-up LLM call.
	r.llm.waitCalls(t, 2)
	req1 := r.llm.req(1)
	wantHist := []provider.Message{
		{Role: "user", Content: "weather and time in SF"},
		{Role: "assistant", ToolCalls: calls},
		{Role: "tool", ToolCallID: "call_1", Content: `{"temp_c":21}`},
		{Role: "tool", ToolCallID: "call_2", Content: `{"time":"14:00"}`},
	}
	if !reflect.DeepEqual(req1.History, wantHist) {
		t.Fatalf("round 1 history =\n%+v\nwant:\n%+v", req1.History, wantHist)
	}

	// Follow-up LLM returns final spoken answer.
	r.llm.sink(1)(provider.LLMChunk{Text: "It is 21 degrees and 2 PM.", Final: true})
	r.tts.sink(provider.TTSAudio{First: true, PCM: pcm(320, 3), Final: true})
	r.s.PumpFrame()
	r.s.PumpFrame()

	if st := r.s.Stats(); st.State != state.Listening || st.TurnsAnswered != 1 {
		t.Fatalf("stats = %+v", st)
	}
	logs := r.logBuf.String()
	if !strings.Contains(logs, "msg=tool_call_started") || !strings.Contains(logs, "msg=tool_call_completed") {
		t.Fatalf("expected tool_call_started and tool_call_completed in logs:\n%s", logs)
	}
	if !strings.Contains(logs, "tool_call_id=call_1") || !strings.Contains(logs, "tool_call_id=call_2") || !strings.Contains(logs, "ok=true") {
		t.Fatalf("missing structured attrs in logs:\n%s", logs)
	}
}

func TestBargeInCancelsInFlightToolExecutionImmediately(t *testing.T) {
	tools := []provider.ToolDef{{Name: "slow_lookup"}}
	toolStarted := make(chan struct{})
	toolCancelled := make(chan error, 1)

	exec := funcToolExecutor{fn: func(ctx context.Context, call provider.ToolCall) (string, error) {
		close(toolStarted)
		<-ctx.Done()
		toolCancelled <- ctx.Err()
		return "", ctx.Err()
	}}

	r := newToolRig(t, tools, exec, 4)
	r.speakAndCommit("check my order")
	r.llm.waitCalls(t, 1)

	r.llm.sink(0)(provider.LLMChunk{
		ToolCalls: []provider.ToolCall{{ID: "call_slow", Name: "slow_lookup", Arguments: `{}`}},
		Final:     true,
	})

	select {
	case <-toolStarted:
	case <-time.After(2 * time.Second):
		t.Fatal("tool never started")
	}

	// User barges in during Thinking (tool_call stage): VAD + ASR triggers lateContinuationLocked -> genCancel().
	r.s.OnVAD(vad.Result{Event: vad.EventSpeechStart, EventTs: r.now, PtsSamples: r.now})
	r.s.OnASR(provider.ASRResult{Text: "actually cancel that", Final: true})

	select {
	case err := <-toolCancelled:
		if !errors.Is(err, context.Canceled) {
			t.Fatalf("tool ctx err = %v, want context.Canceled", err)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("in-flight tool was not cancelled on barge-in")
	}

	// Wait briefly to confirm no follow-up LLM call fires and cancelled tool isn't recorded in history.
	time.Sleep(40 * time.Millisecond)
	if r.llm.calls() != 1 {
		t.Fatalf("LLM calls = %d, want 1 (no follow-up after cancel)", r.llm.calls())
	}
	if hist := r.s.History(); len(hist) != 0 {
		t.Fatalf("history after cancel = %+v, want empty (user turn reopened in carry)", hist)
	}
	logs := r.logBuf.String()
	if !strings.Contains(logs, "msg=tool_call_cancelled") || !strings.Contains(logs, "tool_call_id=call_slow") {
		t.Fatalf("expected tool_call_cancelled in logs:\n%s", logs)
	}
}

func TestMaxToolRoundsCapsFollowUpAndStopsInfiniteLoop(t *testing.T) {
	tools := []provider.ToolDef{{Name: "step"}}
	exec := funcToolExecutor{fn: func(_ context.Context, call provider.ToolCall) (string, error) {
		return "ok:" + call.ID, nil
	}}

	r := newToolRig(t, tools, exec, 2)
	r.speakAndCommit("run steps")
	r.llm.waitCalls(t, 1)

	// Round 1 tool call
	r.llm.sink(0)(provider.LLMChunk{
		ToolCalls: []provider.ToolCall{{ID: "c1", Name: "step", Arguments: `{}`}},
		Final:     true,
	})
	r.llm.waitCalls(t, 2)
	if len(r.llm.req(1).Tools) != 1 {
		t.Fatalf("round 1 should still include tools, got %+v", r.llm.req(1).Tools)
	}

	// Round 2 tool call (reaches MaxToolRounds=2)
	r.llm.sink(1)(provider.LLMChunk{
		ToolCalls: []provider.ToolCall{{ID: "c2", Name: "step", Arguments: `{}`}},
		Final:     true,
	})
	r.llm.waitCalls(t, 3)
	if len(r.llm.req(2).Tools) != 0 {
		t.Fatalf("round 2 (at MaxToolRounds) should omit tools to force final answer, got %+v", r.llm.req(2).Tools)
	}

	// If a stubborn LLM still emits tool calls beyond MaxToolRounds, session fails cleanly instead of looping.
	r.llm.sink(2)(provider.LLMChunk{
		ToolCalls: []provider.ToolCall{{ID: "c3", Name: "step", Arguments: `{}`}},
		Final:     true,
	})
	if st := r.s.Stats(); st.State != state.Listening {
		t.Fatalf("state after exceeding MaxToolRounds = %s, want Listening", st.State)
	}
	if n := telemetry.Count(r.tl.Events(), telemetry.InferenceDegraded); n != 1 {
		t.Fatalf("InferenceDegraded count = %d, want 1", n)
	}
}

func TestToolErrorPassedBackToLLMAndLogsFailure(t *testing.T) {
	tools := []provider.ToolDef{{Name: "lookup"}}
	exec := funcToolExecutor{fn: func(_ context.Context, _ provider.ToolCall) (string, error) {
		return "", errors.New("db unavailable")
	}}

	r := newToolRig(t, tools, exec, 4)
	r.speakAndCommit("look up account")
	r.llm.waitCalls(t, 1)

	r.llm.sink(0)(provider.LLMChunk{
		ToolCalls: []provider.ToolCall{{ID: "c_err", Name: "lookup", Arguments: `{}`}},
		Final:     true,
	})
	r.llm.waitCalls(t, 2)

	h := r.llm.req(1).History
	last := h[len(h)-1]
	if last.Role != "tool" || last.ToolCallID != "c_err" || last.Content != "error: db unavailable" {
		t.Fatalf("last history message = %+v", last)
	}
	logs := r.logBuf.String()
	if !strings.Contains(logs, "msg=tool_call_completed") || !strings.Contains(logs, "ok=false") || !strings.Contains(logs, "db unavailable") {
		t.Fatalf("expected error details in tool_call_completed log:\n%s", logs)
	}
}

func TestToolCallsWithoutExecutorFailsCleanly(t *testing.T) {
	r := newToolRig(t, []provider.ToolDef{{Name: "ping"}}, nil, 4)
	r.speakAndCommit("ping")
	r.llm.waitCalls(t, 1)

	r.llm.sink(0)(provider.LLMChunk{
		ToolCalls: []provider.ToolCall{{ID: "c1", Name: "ping", Arguments: `{}`}},
		Final:     true,
	})
	if st := r.s.Stats(); st.State != state.Listening {
		t.Fatalf("state = %s, want Listening", st.State)
	}
	if n := telemetry.Count(r.tl.Events(), telemetry.InferenceDegraded); n != 1 {
		t.Fatalf("InferenceDegraded = %d, want 1", n)
	}
}

func TestBuildLLMRequestNeverStartsWithOrphanedToolMessage(t *testing.T) {
	r := newToolRig(t, nil, nil, 4)
	r.s.mu.Lock()
	r.s.maxHistory = 3
	r.s.hist = []provider.Message{
		{Role: "user", Content: "q1"},
		{Role: "assistant", ToolCalls: []provider.ToolCall{{ID: "c1", Name: "f", Arguments: "{}"}}},
		{Role: "tool", ToolCallID: "c1", Content: "res1"},
		{Role: "assistant", Content: "a1"},
		{Role: "user", Content: "q2"},
	}
	req := r.s.buildLLMRequestLocked(1, 1, "q2", false, false)
	r.s.mu.Unlock()

	if len(req.History) != 2 || req.History[0].Role != "assistant" || req.History[1].Role != "user" {
		t.Fatalf("truncated history = %+v, want leading tool message trimmed", req.History)
	}
}
