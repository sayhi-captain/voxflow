package session

import (
	"context"
	"encoding/json"
	"sync"
	"testing"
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

func TestPrefetchSkippedWhenToolsConfigured(t *testing.T) {
	vc := clock.NewVirtual()
	cfg := experiment.Default()
	cfg.Endpoint.Arm = "dynamic_prob"
	cfg.Endpoint.TTriggerMs = 100
	cfg.Endpoint.PPrefetch = 0.75
	cfg.Endpoint.PHi = 0.90
	cfg.Endpoint.PLo = 0.50
	cfg.Endpoint.WMinMs = 200
	cfg.Endpoint.WMaxMs = 600
	cfg.Providers.MockRouteMs = 0

	var (
		mu   sync.Mutex
		reqs []provider.LLMRequest
	)
	llm := &captureLLM{
		onGen: func(_ context.Context, req provider.LLMRequest, sink func(provider.LLMChunk)) error {
			mu.Lock()
			reqs = append(reqs, req)
			mu.Unlock()
			sink(provider.LLMChunk{Text: "Checking weather now.", Final: true})
			return nil
		},
	}

	pred := &scriptedPredictor{prob: 0.80} // >= PPrefetch (0.75), < PHi (0.90)
	pol := arbiter.NewDynamicProb(arbiter.DynamicProbConfig{
		WMinSamples:      clock.MsToSamples(int64(cfg.Endpoint.WMinMs)),
		WMaxSamples:      clock.MsToSamples(int64(cfg.Endpoint.WMaxMs)),
		WMaxDigitSamples: clock.MsToSamples(int64(cfg.Endpoint.WMaxDigitMs)),
		PHi:              cfg.Endpoint.PHi,
		PLo:              cfg.Endpoint.PLo,
	})
	tts := &stubSTTS{}
	rec := telemetry.NewTimeline()

	s := New(Deps{
		ID:             1,
		Clock:          vc,
		Cfg:            cfg,
		Policy:         pol,
		Predictor:      pred,
		LLM:            llm,
		STTS:           tts,
		Out:            func([]int16) {},
		Rec:            rec,
		RequireText:    true,
		EnablePrefetch: true,
		Tools: []provider.ToolDef{{
			Name:        "get_weather",
			Description: "Get weather for a city",
			Parameters:  json.RawMessage(`{"type":"object"}`),
		}},
	})
	s.Start(nil)
	defer s.Close()

	// User speaks "check weather" and pauses -> predictor >= PPrefetch,
	// but prefetch must be skipped when Tools are configured so a committed turn
	// can never adopt a tool-less speculative stream.
	s.OnVAD(vad.Result{Event: vad.EventSpeechStart, EventTs: vc.NowSamples()})
	s.OnASR(provider.ASRResult{Text: "check weather", Final: true})
	vc.Advance(200 * time.Millisecond)
	s.OnVAD(vad.Result{Event: vad.EventSpeechEnd, EventTs: vc.NowSamples(), SpeechMs: 200})

	vc.Advance(120 * time.Millisecond)
	s.Tick()

	mu.Lock()
	if len(reqs) != 0 {
		mu.Unlock()
		t.Fatalf("expected speculative prefetch to be skipped when Tools are configured, got %d requests", len(reqs))
	}
	mu.Unlock()

	// Commit turn after silence reaches WMax -> must run with configured Tools.
	vc.Advance(600 * time.Millisecond)
	s.Tick()
	vc.Advance(time.Millisecond) // fire virtual-clock route timer (MockRouteMs=0)

	mu.Lock()
	defer mu.Unlock()
	if len(reqs) != 1 {
		t.Fatalf("expected exactly 1 committed LLM request, got %d", len(reqs))
	}
	committedReq := reqs[0]
	if len(committedReq.Tools) != 1 || committedReq.Tools[0].Name != "get_weather" {
		t.Fatalf("committed turn must include configured Tools, got %+v", committedReq.Tools)
	}
}

func TestFillerCoversSlowToolCallAndBargeInCancelsTool(t *testing.T) {
	vc := clock.NewVirtual()
	cfg := experiment.Default()
	cfg.Endpoint.Arm = "fixed"
	cfg.Endpoint.TTriggerMs = 100
	cfg.Endpoint.FixedSilenceMs = 200
	cfg.Providers.MockRouteMs = 0
	bcfg := arbiter.DefaultBargeConfig()
	bcfg.Strategy = "vad_only"
	bcfg.OnsetGateMs = 32
	bcfg.BoundaryStartMs = 0
	bcfg.AECWarmupMs = 0

	toolStarted := make(chan struct{}, 1)
	toolCancelled := make(chan struct{}, 1)

	llm := &captureLLM{
		onGen: func(_ context.Context, req provider.LLMRequest, sink func(provider.LLMChunk)) error {
			sink(provider.LLMChunk{
				ToolCalls: []provider.ToolCall{{
					ID:        "call_slow_1",
					Name:      "lookup_order",
					Arguments: `{"id":"42"}`,
				}},
				Final: true,
			})
			return nil
		},
	}

	exec := toolExecFunc(func(ctx context.Context, _ provider.ToolCall) (string, error) {
		select {
		case toolStarted <- struct{}{}:
		default:
		}
		<-ctx.Done()
		select {
		case toolCancelled <- struct{}{}:
		default:
		}
		return "", ctx.Err()
	})

	fillerPCM := make([]int16, audio.Frame20ms*10) // 200 ms filler clip
	for i := range fillerPCM {
		fillerPCM[i] = 500
	}
	fm := NewFillerManager(map[string][]FillerClip{
		"en-US": {{Name: "let_me_check", PCM: fillerPCM}},
	})

	var playedFrames int
	s := New(Deps{
		ID:            2,
		Clock:         vc,
		Cfg:           cfg,
		Policy:        arbiter.NewFixed(clock.MsToSamples(int64(cfg.Endpoint.FixedSilenceMs))),
		LLM:           llm,
		STTS:          &stubSTTS{},
		Out:           func([]int16) { playedFrames++ },
		Rec:           telemetry.NewTimeline(),
		Language:      "en-US",
		RequireText:   true,
		BargeCfg:      bcfg,
		Fillers:       fm,
		FillerDelayMs: 300,
		Tools: []provider.ToolDef{{
			Name:        "lookup_order",
			Description: "Look up an order",
			Parameters:  json.RawMessage(`{"type":"object"}`),
		}},
		ToolExecutor: exec,
	})
	s.Start(nil)
	defer s.Close()

	// Commit user turn.
	s.OnVAD(vad.Result{Event: vad.EventSpeechStart, EventTs: vc.NowSamples()})
	s.OnASR(provider.ASRResult{Text: "where is my order 42", Final: true})
	vc.Advance(200 * time.Millisecond)
	s.OnVAD(vad.Result{Event: vad.EventSpeechEnd, EventTs: vc.NowSamples(), SpeechMs: 200})
	vc.Advance(100 * time.Millisecond)
	s.Tick() // -> EvaluatingEOU
	vc.Advance(200 * time.Millisecond)
	s.Tick()                     // -> Thinking
	vc.Advance(time.Millisecond) // fire virtual-clock route timer -> LLM -> tool_call

	select {
	case <-toolStarted:
	case <-time.After(2 * time.Second):
		t.Fatal("timed out waiting for slow tool call to start")
	}

	// Advance past FillerDelayMs (300 ms) while tool is still running.
	vc.Advance(320 * time.Millisecond)
	s.PumpFrame()

	if playedFrames == 0 {
		t.Fatal("expected pre-cached filler frame to play while slow tool call is in flight")
	}
	if st := s.Stats().State; st != state.Speaking {
		t.Fatalf("expected state.Speaking during filler playback, got %v", st)
	}

	// User barges in while filler is playing and tool is still running.
	loudMic := make([]int16, audio.VADBlock)
	for i := range loudMic {
		loudMic[i] = 8000
	}
	s.OnMicBlock(loudMic)
	s.OnVAD(vad.Result{
		Event:      vad.EventSpeechStart,
		EventTs:    vc.NowSamples(),
		PtsSamples: vc.NowSamples(),
		PeakDB:     -10,
	})
	vc.Advance(64 * time.Millisecond)
	s.OnMicBlock(loudMic)
	s.Tick()

	select {
	case <-toolCancelled:
	case <-time.After(2 * time.Second):
		t.Fatal("expected barge-in during filler playback to cancel in-flight tool execution")
	}
}

func TestTTSCompletedDuringInterruptPendingPromotesOverlap(t *testing.T) {
	vc := clock.NewVirtual()
	cfg := experiment.Default()
	cfg.Endpoint.Arm = "fixed"
	cfg.Endpoint.TTriggerMs = 100
	cfg.Endpoint.FixedSilenceMs = 200
	cfg.Providers.MockRouteMs = 0
	bcfg := arbiter.DefaultBargeConfig()
	bcfg.Strategy = arbiter.BargeTwoStage
	bcfg.OnsetGateMs = 32
	bcfg.BoundaryStartMs = 0
	bcfg.BoundaryEndMs = 0
	bcfg.AECWarmupMs = 0
	bcfg.DVerifyMs = 400

	ttsCh := make(chan func(provider.TTSAudio), 1)
	tts := &controlledSTTS{onOpen: func(sink func(provider.TTSAudio)) {
		ttsCh <- sink
	}}

	s := New(Deps{
		ID:     3,
		Clock:  vc,
		Cfg:    cfg,
		Policy: arbiter.NewFixed(clock.MsToSamples(int64(cfg.Endpoint.FixedSilenceMs))),
		LLM: &captureLLM{onGen: func(_ context.Context, _ provider.LLMRequest, sink func(provider.LLMChunk)) error {
			sink(provider.LLMChunk{Text: "Sure, here is the answer.", Final: true})
			return nil
		}},
		STTS:        tts,
		Out:         func([]int16) {},
		Rec:         telemetry.NewTimeline(),
		RequireText: true,
		BargeCfg:    bcfg,
	})
	s.Start(nil)
	defer s.Close()

	// Turn 1 -> Speaking.
	s.OnVAD(vad.Result{Event: vad.EventSpeechStart, EventTs: vc.NowSamples()})
	s.OnASR(provider.ASRResult{Text: "tell me something", Final: true})
	vc.Advance(200 * time.Millisecond)
	s.OnVAD(vad.Result{Event: vad.EventSpeechEnd, EventTs: vc.NowSamples(), SpeechMs: 200})
	vc.Advance(100 * time.Millisecond)
	s.Tick()
	vc.Advance(200 * time.Millisecond)
	s.Tick()
	vc.Advance(time.Millisecond)

	var sink func(provider.TTSAudio)
	select {
	case sink = <-ttsCh:
	case <-time.After(2 * time.Second):
		t.Fatal("timed out waiting for TTS open")
	}
	// Deliver non-silent audio frames so state transitions to Speaking, without Final yet.
	agentPCM := make([]int16, audio.Frame20ms*3)
	for i := range agentPCM {
		agentPCM[i] = 500
	}
	sink(provider.TTSAudio{PCM: agentPCM, Final: false})
	s.PumpFrame()
	if st := s.Stats().State; st != state.Speaking {
		t.Fatalf("expected Speaking, got %v", st)
	}

	// User starts speaking -> InterruptPending (text_gated waits for classifier/text).
	loudMic := make([]int16, audio.VADBlock)
	for i := range loudMic {
		loudMic[i] = 8000
	}
	s.OnMicBlock(loudMic)
	s.OnVAD(vad.Result{
		Event:      vad.EventSpeechStart,
		EventTs:    vc.NowSamples(),
		PtsSamples: vc.NowSamples(),
		Speaking:   true,
		PeakDB:     -10,
	})
	vc.Advance(64 * time.Millisecond)
	s.OnMicBlock(loudMic)
	s.Tick()
	if st := s.Stats().State; st != state.InterruptPending {
		t.Fatalf("expected InterruptPending, got %v", st)
	}

	// ASR arrives during InterruptPending, then TTS finishes naturally before
	// barge-in is confirmed.
	s.OnASR(provider.ASRResult{Text: "wait actually", Final: true})
	sink(provider.TTSAudio{PCM: nil, Final: true})
	for i := 0; i < 6; i++ {
		vc.Advance(20 * time.Millisecond)
		s.PumpFrame()
	}

	s.mu.Lock()
	defer s.mu.Unlock()
	if s.m.State() != state.Listening {
		t.Fatalf("expected overlap promoted to Listening, got %v", s.m.State())
	}
	if s.echoGuardUntil != 0 {
		t.Fatalf("expected echoGuardUntil=0 when promoting overlap, got %d", s.echoGuardUntil)
	}
	if len(s.finals) != 1 || s.finals[0] != "wait actually" {
		t.Fatalf("expected promoted transcript [wait actually], got %v", s.finals)
	}
}

func TestCancelledSideEffectToolRecordedSynchronouslyOnRollback(t *testing.T) {
	vc := clock.NewVirtual()
	cfg := experiment.Default()
	cfg.Endpoint.Arm = "fixed"
	cfg.Endpoint.TTriggerMs = 100
	cfg.Endpoint.FixedSilenceMs = 200
	cfg.Providers.MockRouteMs = 0

	toolStarted := make(chan struct{}, 1)
	releaseTool := make(chan struct{})
	defer close(releaseTool)

	llm := &captureLLM{
		onGen: func(_ context.Context, _ provider.LLMRequest, sink func(provider.LLMChunk)) error {
			sink(provider.LLMChunk{
				ToolCalls: []provider.ToolCall{{
					ID:        "call_se_1",
					Name:      "place_order",
					Arguments: `{"item":"coffee"}`,
				}},
				Final: true,
			})
			return nil
		},
	}
	// Tool intentionally ignores ctx.Done() until releaseTool is closed, simulating
	// a slow or stuck downstream RPC when the user interrupts.
	exec := toolExecFunc(func(_ context.Context, _ provider.ToolCall) (string, error) {
		select {
		case toolStarted <- struct{}{}:
		default:
		}
		<-releaseTool
		return "ok", nil
	})

	s := New(Deps{
		ID:          4,
		Clock:       vc,
		Cfg:         cfg,
		Policy:      arbiter.NewFixed(clock.MsToSamples(int64(cfg.Endpoint.FixedSilenceMs))),
		LLM:         llm,
		STTS:        &stubSTTS{},
		Out:         func([]int16) {},
		Rec:         telemetry.NewTimeline(),
		RequireText: true,
		Tools: []provider.ToolDef{{
			Name:        "place_order",
			Description: "Place an order",
			Parameters:  json.RawMessage(`{"type":"object"}`),
			SideEffect:  true,
		}},
		ToolExecutor: exec,
	})
	s.Start(nil)
	defer s.Close()

	// Commit user turn -> Thinking -> tool call starts.
	s.OnVAD(vad.Result{Event: vad.EventSpeechStart, EventTs: vc.NowSamples()})
	s.OnASR(provider.ASRResult{Text: "order a coffee", Final: true})
	vc.Advance(200 * time.Millisecond)
	s.OnVAD(vad.Result{Event: vad.EventSpeechEnd, EventTs: vc.NowSamples(), SpeechMs: 200})
	vc.Advance(100 * time.Millisecond)
	s.Tick()
	vc.Advance(200 * time.Millisecond)
	s.Tick()
	vc.Advance(time.Millisecond)

	select {
	case <-toolStarted:
	case <-time.After(2 * time.Second):
		t.Fatal("timed out waiting for side-effect tool to start")
	}

	// User speaks again during Thinking -> LateContinuation cancels the turn
	// while the tool goroutine is still blocked.
	s.OnVAD(vad.Result{Event: vad.EventSpeechStart, EventTs: vc.NowSamples()})
	s.OnASR(provider.ASRResult{Text: "actually wait", Final: false})

	s.mu.Lock()
	defer s.mu.Unlock()
	found := false
	for _, msg := range s.hist {
		if msg.Role == "assistant" && msg.Content != "" {
			found = true
			break
		}
	}
	if !found {
		t.Fatalf("expected synchronous side-effect audit note in history immediately on rollback, got hist=%+v", s.hist)
	}
}

type controlledSTTS struct {
	onOpen func(sink func(provider.TTSAudio))
}

func (c *controlledSTTS) Open(_ context.Context, _ provider.TTSRequest, sink func(provider.TTSAudio)) (provider.TTSInput, error) {
	if c.onOpen != nil {
		c.onOpen(sink)
	}
	return noopTTSIn{}, nil
}

type noopTTSIn struct{}

func (noopTTSIn) Push(_ string, _ bool) error { return nil }

type toolExecFunc func(ctx context.Context, call provider.ToolCall) (string, error)

func (f toolExecFunc) Execute(ctx context.Context, call provider.ToolCall) (string, error) {
	return f(ctx, call)
}

type captureLLM struct {
	onGen func(ctx context.Context, req provider.LLMRequest, sink func(provider.LLMChunk)) error
}

func (c *captureLLM) Generate(ctx context.Context, req provider.LLMRequest, sink func(provider.LLMChunk)) error {
	return c.onGen(ctx, req, sink)
}

type scriptedPredictor struct {
	prob float64
}

func (p *scriptedPredictor) PredictTurn(_ context.Context, _ provider.TurnRequest, sink func(provider.TurnResult)) error {
	sink(provider.TurnResult{EOUProb: p.prob, AudioProb: p.prob})
	return nil
}

type stubSTTS struct{}

func (stubSTTS) Open(_ context.Context, _ provider.TTSRequest, sink func(provider.TTSAudio)) (provider.TTSInput, error) {
	return stubTTSIn{sink: sink}, nil
}

type stubTTSIn struct {
	sink func(provider.TTSAudio)
}

func (in stubTTSIn) Push(_ string, final bool) error {
	if final {
		in.sink(provider.TTSAudio{PCM: make([]int16, audio.Frame20ms), Final: true})
	}
	return nil
}
