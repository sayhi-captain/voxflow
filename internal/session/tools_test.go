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

func TestToolRoundRollbackOnFollowUpErrorAndLateContinuation(t *testing.T) {
	tools := []provider.ToolDef{{Name: "lookup"}}
	exec := funcToolExecutor{fn: func(_ context.Context, call provider.ToolCall) (string, error) {
		return "ok:" + call.ID, nil
	}}

	// Case 1: follow-up LLM fails after a completed tool round -> entire turn
	// (user + assistant tool_calls + tool result) must be rolled back.
	r1 := newToolRig(t, tools, exec, 4)
	r1.speakAndCommit("check order 42")
	r1.llm.waitCalls(t, 1)
	r1.llm.sink(0)(provider.LLMChunk{
		ToolCalls: []provider.ToolCall{{ID: "c1", Name: "lookup", Arguments: `{}`}},
		Final:     true,
	})
	r1.llm.waitCalls(t, 2)
	r1.llm.sink(1)(provider.LLMChunk{Err: errors.New("upstream 500")})

	if st := r1.s.Stats(); st.State != state.Listening {
		t.Fatalf("state after follow-up error = %s, want Listening", st.State)
	}
	if hist := r1.s.History(); len(hist) != 0 {
		t.Fatalf("history after follow-up error = %+v, want empty rollback", hist)
	}

	// Case 2: user speaks late continuation while follow-up LLM is still thinking ->
	// entire tool round must be rolled back so next commit doesn't leave orphaned tool messages.
	r2 := newToolRig(t, tools, exec, 4)
	r2.speakAndCommit("check order 99")
	r2.llm.waitCalls(t, 1)
	r2.llm.sink(0)(provider.LLMChunk{
		ToolCalls: []provider.ToolCall{{ID: "c2", Name: "lookup", Arguments: `{}`}},
		Final:     true,
	})
	r2.llm.waitCalls(t, 2)

	r2.s.OnVAD(vad.Result{Event: vad.EventSpeechStart, EventTs: r2.now, PtsSamples: r2.now})
	r2.s.OnASR(provider.ASRResult{Text: "and also shipping", Final: true})

	if hist := r2.s.History(); len(hist) != 0 {
		t.Fatalf("history after late continuation post-tool = %+v, want empty rollback", hist)
	}
}

func TestToolCallTimeoutReportsErrorWithoutFailingTurn(t *testing.T) {
	tools := []provider.ToolDef{
		{Name: "slow_api", TimeoutMs: 50},
	}
	exec := funcToolExecutor{fn: func(ctx context.Context, _ provider.ToolCall) (string, error) {
		<-ctx.Done()
		return "", ctx.Err()
	}}

	r := newToolRig(t, tools, exec, 4)
	r.speakAndCommit("check slow api")
	r.llm.waitCalls(t, 1)

	r.llm.sink(0)(provider.LLMChunk{
		ToolCalls: []provider.ToolCall{{ID: "c_timeout", Name: "slow_api", Arguments: `{}`}},
		Final:     true,
	})
	// Tool times out after 50ms, but turn stays alive and feeds timeout error to round 2.
	r.llm.waitCalls(t, 2)
	h := r.llm.req(1).History
	last := h[len(h)-1]
	if last.Role != "tool" || last.ToolCallID != "c_timeout" || !strings.Contains(last.Content, "timed out after 50ms") {
		t.Fatalf("expected timeout tool result, got %+v", last)
	}

	r.llm.sink(1)(provider.LLMChunk{Text: "That service timed out.", Final: true})
	r.tts.sink(provider.TTSAudio{First: true, PCM: pcm(320, 5), Final: true})
	r.s.PumpFrame()
	r.s.PumpFrame()
	if st := r.s.Stats(); st.State != state.Listening || st.TurnsAnswered != 1 {
		t.Fatalf("stats = %+v, want Listening & TurnsAnswered=1", st)
	}
}

func TestToolCallIdempotencyKeyAndSideEffectBargeInAuditNote(t *testing.T) {
	tools := []provider.ToolDef{
		{Name: "charge_card", SideEffect: true},
	}
	started := make(chan provider.ToolCall, 1)
	cancelled := make(chan struct{}, 1)
	exec := funcToolExecutor{fn: func(ctx context.Context, call provider.ToolCall) (string, error) {
		started <- call
		<-ctx.Done()
		cancelled <- struct{}{}
		return "", ctx.Err()
	}}

	r := newToolRig(t, tools, exec, 4)
	r.s.mu.Lock()
	r.s.d.CallUUID = "11111111-2222-4333-8444-555555555555"
	r.s.mu.Unlock()

	r.speakAndCommit("charge my card ten dollars")
	r.llm.waitCalls(t, 1)
	r.llm.sink(0)(provider.LLMChunk{
		ToolCalls: []provider.ToolCall{{ID: "call_pay_1", Name: "charge_card", Arguments: `{"amount":10}`}},
		Final:     true,
	})

	var gotCall provider.ToolCall
	select {
	case gotCall = <-started:
	case <-time.After(2 * time.Second):
		t.Fatal("side-effect tool never started")
	}
	wantPrefix := "11111111-2222-4333-8444-555555555555:charge_card:"
	if !strings.HasPrefix(gotCall.IdempotencyKey, wantPrefix) || len(gotCall.IdempotencyKey) != len(wantPrefix)+16 {
		t.Fatalf("IdempotencyKey = %q, want prefix %q + 16 hex chars", gotCall.IdempotencyKey, wantPrefix)
	}
	wantKey := gotCall.IdempotencyKey

	// Barge in while side-effect tool is in flight.
	r.s.OnVAD(vad.Result{Event: vad.EventSpeechStart, EventTs: r.now, PtsSamples: r.now})
	r.s.OnASR(provider.ASRResult{Text: "wait hold on", Final: true})

	select {
	case <-cancelled:
	case <-time.After(2 * time.Second):
		t.Fatal("side-effect tool was not cancelled on barge-in")
	}
	// Give the goroutine a moment to append the audit note.
	deadline := time.Now().Add(1 * time.Second)
	for time.Now().Before(deadline) {
		if len(r.s.History()) > 0 {
			break
		}
		time.Sleep(5 * time.Millisecond)
	}
	hist := r.s.History()
	if len(hist) != 1 || hist[0].Role != "assistant" ||
		!strings.Contains(hist[0].Content, "charge_card") ||
		!strings.Contains(hist[0].Content, wantKey) {
		t.Fatalf("expected side-effect audit note in history, got %+v", hist)
	}
}

func TestCompletedSideEffectPreservedAcrossRollbackAndReusesIdempotencyKey(t *testing.T) {
	tools := []provider.ToolDef{
		{Name: "book_table", SideEffect: true},
	}
	var keys []string
	var mu sync.Mutex
	exec := funcToolExecutor{fn: func(_ context.Context, call provider.ToolCall) (string, error) {
		mu.Lock()
		keys = append(keys, call.IdempotencyKey)
		mu.Unlock()
		return `{"reservation_id":"res_777","time":"19:00"}`, nil
	}}

	r := newToolRig(t, tools, exec, 4)
	r.s.mu.Lock()
	r.s.d.CallUUID = "aaaaaaaa-bbbb-4ccc-8ddd-eeeeeeeeeeee"
	r.s.mu.Unlock()

	r.speakAndCommit("book a table for 7")
	r.llm.waitCalls(t, 1)
	r.llm.sink(0)(provider.LLMChunk{
		ToolCalls: []provider.ToolCall{{ID: "call_1", Name: "book_table", Arguments: `{"party":2,"time":"19:00"}`}},
		Final:     true,
	})
	// Tool completes and follow-up LLM is now thinking.
	r.llm.waitCalls(t, 2)

	// User adds a late continuation before agent speaks -> triggers dropTurnHistoryLocked.
	r.s.OnVAD(vad.Result{Event: vad.EventSpeechStart, EventTs: r.now, PtsSamples: r.now})
	r.s.OnASR(provider.ASRResult{Text: "actually make it 8", Final: true})

	hist := r.s.History()
	if len(hist) != 1 || hist[0].Role != "assistant" ||
		!strings.Contains(hist[0].Content, "book_table") ||
		!strings.Contains(hist[0].Content, "already completed before turn rollback") ||
		!strings.Contains(hist[0].Content, "res_777") {
		t.Fatalf("expected completed side-effect audit note preserved across rollback, got %+v", hist)
	}

	// Now commit the merged utterance and simulate a retry with a new ToolCall.ID
	// and reordered JSON keys -> must derive the exact same IdempotencyKey.
	endTs := r.now + 16000
	r.stepTo(endTs)
	r.s.OnVAD(vad.Result{Event: vad.EventSpeechEnd, EventTs: endTs, PtsSamples: endTs})
	r.stepTo(endTs + clock.MsToSamples(int64(r.cfg.Endpoint.FixedSilenceMs)) + 10*blk)
	r.llm.waitCalls(t, 3)

	// The audit note must be visible to the LLM on the re-sent turn.
	req2 := r.llm.req(2)
	if len(req2.History) < 2 || !strings.Contains(req2.History[0].Content, "book_table") {
		t.Fatalf("expected audit note in re-sent LLM history, got %+v", req2.History)
	}

	r.llm.sink(2)(provider.LLMChunk{
		ToolCalls: []provider.ToolCall{{ID: "call_999_new", Name: "book_table", Arguments: `{ "time": "19:00", "party": 2 }`}},
		Final:     true,
	})
	r.llm.waitCalls(t, 4)

	mu.Lock()
	defer mu.Unlock()
	if len(keys) != 2 {
		t.Fatalf("expected 2 tool executions, got %d", len(keys))
	}
	if keys[0] != keys[1] {
		t.Fatalf("idempotency keys differed across rollback retry: %q vs %q", keys[0], keys[1])
	}
}

func TestSideEffectToolTimeoutWarnsLLMAndPreservesAuditOnRollback(t *testing.T) {
	tools := []provider.ToolDef{
		{Name: "charge_card", SideEffect: true, TimeoutMs: 40},
	}
	exec := funcToolExecutor{fn: func(ctx context.Context, _ provider.ToolCall) (string, error) {
		<-ctx.Done()
		return "", ctx.Err()
	}}

	r := newToolRig(t, tools, exec, 4)
	r.s.mu.Lock()
	r.s.d.CallUUID = "22222222-3333-4444-8555-666666666666"
	r.s.mu.Unlock()

	r.speakAndCommit("charge fifty dollars")
	r.llm.waitCalls(t, 1)
	r.llm.sink(0)(provider.LLMChunk{
		ToolCalls: []provider.ToolCall{{ID: "c_se_to", Name: "charge_card", Arguments: `{"amount":50}`}},
		Final:     true,
	})
	r.llm.waitCalls(t, 2)

	h := r.llm.req(1).History
	last := h[len(h)-1]
	if last.Role != "tool" ||
		!strings.Contains(last.Content, "may have already completed") ||
		!strings.Contains(last.Content, "idempotency_key=22222222-3333-4444-8555-666666666666:charge_card:") {
		t.Fatalf("expected side-effect timeout warning to LLM, got %+v", last)
	}

	// Follow-up LLM fails -> rollback must preserve a timed-out side-effect audit note.
	r.llm.sink(1)(provider.LLMChunk{Err: errors.New("upstream 502")})
	hist := r.s.History()
	if len(hist) != 1 || hist[0].Role != "assistant" ||
		!strings.Contains(hist[0].Content, "charge_card") ||
		!strings.Contains(hist[0].Content, "timed out before turn rollback") {
		t.Fatalf("expected timed-out side-effect audit note after rollback, got %+v", hist)
	}
}
