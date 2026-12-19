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

func TestPrefetchOmitsToolsWhileCommittedIncludesTools(t *testing.T) {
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

	// User speaks "check weather" and pauses -> triggers prefetch (with Tools omitted).
	s.OnVAD(vad.Result{Event: vad.EventSpeechStart, EventTs: vc.NowSamples()})
	s.OnASR(provider.ASRResult{Text: "check weather", Final: true})
	vc.Advance(200 * time.Millisecond)
	s.OnVAD(vad.Result{Event: vad.EventSpeechEnd, EventTs: vc.NowSamples(), SpeechMs: 200})

	// Advance past TTriggerMs -> EvaluatingEOU -> PredictTurn(0.80) -> speculative prefetch starts.
	vc.Advance(120 * time.Millisecond)
	s.Tick()

	mu.Lock()
	if len(reqs) != 1 {
		mu.Unlock()
		t.Fatalf("expected 1 speculative prefetch LLM request, got %d", len(reqs))
	}
	if len(reqs[0].Tools) != 0 {
		mu.Unlock()
		t.Fatalf("speculative prefetch must omit Tools (side-effect-free), got %d tools", len(reqs[0].Tools))
	}
	mu.Unlock()

	// User adds more words ("in Tokyo") and predictor drops below PPrefetch so
	// the earlier prefetch is cancelled and no new prefetch starts; committed turn
	// must run via onRoute and include Tools.
	pred.prob = 0.50
	s.OnASR(provider.ASRResult{Text: "in Tokyo", Final: true})
	vc.Advance(600 * time.Millisecond)
	s.Tick()
	vc.Advance(time.Millisecond) // fire virtual-clock route timer (MockRouteMs=0)

	mu.Lock()
	defer mu.Unlock()
	if len(reqs) < 2 {
		t.Fatalf("expected committed LLM request after prefetch mismatch, got %d total requests", len(reqs))
	}
	committedReq := reqs[len(reqs)-1]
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
