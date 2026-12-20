package calibrate

import (
	"context"
	"encoding/json"
	"errors"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/sayhi-captain/voxflow/internal/arbiter"
	"github.com/sayhi-captain/voxflow/internal/audio"
	"github.com/sayhi-captain/voxflow/internal/clock"
	"github.com/sayhi-captain/voxflow/internal/experiment"
	"github.com/sayhi-captain/voxflow/internal/provider"
	"github.com/sayhi-captain/voxflow/internal/session"
	"github.com/sayhi-captain/voxflow/internal/telemetry"
	"github.com/sayhi-captain/voxflow/internal/vad"
)

type g3ToolExec func(ctx context.Context, call provider.ToolCall) (string, error)

func (f g3ToolExec) Execute(ctx context.Context, call provider.ToolCall) (string, error) {
	return f(ctx, call)
}

type g3LLM struct {
	mu     sync.Mutex
	reqs   []provider.LLMRequest
	sinks  []func(provider.LLMChunk)
	notify chan int
}

func newG3LLM() *g3LLM { return &g3LLM{notify: make(chan int, 16)} }

func (l *g3LLM) Generate(_ context.Context, req provider.LLMRequest, sink func(provider.LLMChunk)) error {
	l.mu.Lock()
	l.reqs = append(l.reqs, req)
	l.sinks = append(l.sinks, sink)
	n := len(l.reqs)
	l.mu.Unlock()
	l.notify <- n
	return nil
}

func (l *g3LLM) waitCalls(t *testing.T, want int) {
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

func (l *g3LLM) req(i int) provider.LLMRequest {
	l.mu.Lock()
	defer l.mu.Unlock()
	return l.reqs[i]
}

func (l *g3LLM) sink(i int) func(provider.LLMChunk) {
	l.mu.Lock()
	defer l.mu.Unlock()
	return l.sinks[i]
}

type g3TTSInput struct {
	sink func(provider.TTSAudio)
}

func (in *g3TTSInput) Push(_ string, last bool) error {
	if last {
		pcm := make([]int16, audio.Frame20ms*2)
		in.sink(provider.TTSAudio{First: true, Final: true, DurationMs: 40, PCM: pcm})
	}
	return nil
}

type g3TTS struct{}

func (g3TTS) Open(_ context.Context, _ provider.TTSRequest, sink func(provider.TTSAudio)) (provider.TTSInput, error) {
	return &g3TTSInput{sink: sink}, nil
}

func newG3Session(t *testing.T, llm provider.LLM, exec provider.ToolExecutor, tools []provider.ToolDef) (*session.Session, *clock.Virtual, *telemetry.Timeline, *telemetry.PromRegistry) {
	t.Helper()
	cfg := experiment.Default()
	cfg.Providers.MockRouteMs = 0
	if err := cfg.Validate(); err != nil {
		t.Fatal(err)
	}
	clk := clock.NewVirtual()
	tl := telemetry.NewTimeline()
	prom := telemetry.NewPromRegistry()

	s := session.New(session.Deps{
		ID:           1,
		Clock:        clk,
		Cfg:          cfg,
		Policy:       arbiter.NewFixed(clock.MsToSamples(int64(cfg.Endpoint.FixedSilenceMs))),
		LLM:          llm,
		STTS:         g3TTS{},
		Rec:          promRecorder{tl: tl, prom: prom},
		System:       "Be concise.",
		RequireText:  true,
		Tools:        tools,
		ToolExecutor: exec,
		Out:          func([]int16) {},
	})
	s.Start(nil)
	return s, clk, tl, prom
}

type promRecorder struct {
	tl   *telemetry.Timeline
	prom *telemetry.PromRegistry
}

func (r promRecorder) Emit(e telemetry.Event) {
	r.prom.ObserveEvent(e)
	r.tl.Emit(e)
}

func g3Advance(s *session.Session, clk *clock.Virtual, now *int64, target int64) {
	for *now < target {
		*now += audio.VADBlock
		clk.AdvanceToSamples(*now)
		s.Tick()
		s.PumpFrame()
	}
}

func g3SpeakAndCommit(s *session.Session, clk *clock.Virtual, now *int64, text string) {
	s.OnVAD(vad.Result{Event: vad.EventSpeechStart, EventTs: *now, PtsSamples: *now})
	s.OnASR(provider.ASRResult{Text: text, Final: true})
	endTs := *now + audio.SampleRate
	s.OnVAD(vad.Result{Event: vad.EventSpeechEnd, EventTs: endTs, PtsSamples: endTs})
	g3Advance(s, clk, now, endTs+audio.SampleRate)
}

// TestG3ToolEvalGate verifies end-to-end agentic tool-calling completion,
// argument integrity, telemetry/Prometheus accounting, and clean barge-in
// cancellation with zero stale tool results in conversation history.
func TestG3ToolEvalGate(t *testing.T) {
	tools := []provider.ToolDef{
		{Name: "get_order_status", Description: "Look up an order by ID"},
	}

	t.Run("task_success_and_metrics", func(t *testing.T) {
		llm := newG3LLM()
		var gotArgs string
		exec := g3ToolExec(func(_ context.Context, call provider.ToolCall) (string, error) {
			if call.Name != "get_order_status" {
				t.Errorf("unexpected tool name: %q", call.Name)
			}
			gotArgs = call.Arguments
			return `{"order_id":"ORD-42","status":"shipped"}`, nil
		})
		s, clk, tl, prom := newG3Session(t, llm, exec, tools)
		defer s.Close()

		var now int64
		g3SpeakAndCommit(s, clk, &now, "Where is order ORD-42?")
		llm.waitCalls(t, 1)

		llm.sink(0)(provider.LLMChunk{
			ToolCalls: []provider.ToolCall{{
				ID:        "tc_42",
				Name:      "get_order_status",
				Arguments: `{"order_id":"ORD-42"}`,
			}},
			Final: true,
		})
		llm.waitCalls(t, 2)

		var parsed map[string]string
		if err := json.Unmarshal([]byte(gotArgs), &parsed); err != nil || parsed["order_id"] != "ORD-42" {
			t.Fatalf("tool arguments mismatch: %q (err=%v)", gotArgs, err)
		}
		followUp := llm.req(1)
		foundToolResult := false
		for _, m := range followUp.History {
			if m.Role == "tool" && m.ToolCallID == "tc_42" && strings.Contains(m.Content, `"shipped"`) {
				foundToolResult = true
			}
		}
		if !foundToolResult {
			t.Fatalf("follow-up LLM history missing tool result: %+v", followUp.History)
		}

		// Finish final reply and confirm audio playback starts within SLA.
		llm.sink(1)(provider.LLMChunk{Text: "Order ORD-42 has shipped.", Final: true})
		g3Advance(s, clk, &now, now+audio.SampleRate/2)

		var sawToolEvent, sawFirstAudio bool
		for _, e := range tl.Events() {
			if e.Type == telemetry.ToolCallStarted {
				sawToolEvent = true
			}
			if e.Type == telemetry.TTSFirstAudio {
				sawFirstAudio = true
			}
		}
		if !sawToolEvent || !sawFirstAudio {
			t.Fatalf("expected ToolCallStarted (%v) and TTSFirstAudio (%v)", sawToolEvent, sawFirstAudio)
		}
		if got := prom.ToolCalls.Value(); got != 1 {
			t.Fatalf("prom.ToolCalls = %d, want 1", got)
		}
		if got := prom.TurnsCommitted.Value(); got != 1 {
			t.Fatalf("prom.TurnsCommitted = %d, want 1", got)
		}
	})

	t.Run("interrupted_tool_cleanliness", func(t *testing.T) {
		llm := newG3LLM()
		started := make(chan struct{}, 1)
		cancelled := make(chan error, 1)

		exec := g3ToolExec(func(ctx context.Context, _ provider.ToolCall) (string, error) {
			started <- struct{}{}
			<-ctx.Done()
			cancelled <- ctx.Err()
			return `{"status":"STALE_RESULT"}`, ctx.Err()
		})
		s, clk, _, prom := newG3Session(t, llm, exec, tools)
		defer s.Close()

		var now int64
		g3SpeakAndCommit(s, clk, &now, "Check order ORD-99.")
		llm.waitCalls(t, 1)

		llm.sink(0)(provider.LLMChunk{
			ToolCalls: []provider.ToolCall{{
				ID:        "tc_stale",
				Name:      "get_order_status",
				Arguments: `{"order_id":"ORD-99"}`,
			}},
			Final: true,
		})
		select {
		case <-started:
		case <-time.After(3 * time.Second):
			t.Fatal("timed out waiting for tool execution to start")
		}

		// User interrupts while tool is in flight.
		g3SpeakAndCommit(s, clk, &now, "Never mind, cancel that and tell me the store hours.")
		select {
		case err := <-cancelled:
			if !errors.Is(err, context.Canceled) {
				t.Fatalf("expected context.Canceled, got %v", err)
			}
		case <-time.After(3 * time.Second):
			t.Fatal("timed out waiting for in-flight tool cancellation")
		}

		llm.waitCalls(t, 2)
		nextReq := llm.req(1)
		for _, m := range nextReq.History {
			if m.Role == "tool" || strings.Contains(m.Content, "STALE_RESULT") || m.ToolCallID == "tc_stale" {
				t.Fatalf("stale tool entry leaked into history after barge-in: %+v", nextReq.History)
			}
		}
		if got := prom.TurnsCommitted.Value(); got != 2 {
			t.Fatalf("prom.TurnsCommitted = %d, want 2", got)
		}
		if got := prom.ToolCalls.Value(); got != 1 {
			t.Fatalf("prom.ToolCalls = %d, want 1", got)
		}
	})
}
