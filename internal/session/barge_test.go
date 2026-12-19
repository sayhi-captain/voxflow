package session

import (
	"context"
	"strings"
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

type streamTestLLM struct {
	reply string
}

func (l streamTestLLM) Generate(_ context.Context, _ provider.LLMRequest, sink func(provider.LLMChunk)) error {
	sink(provider.LLMChunk{Text: l.reply, Final: true})
	return nil
}

type streamTestTTS struct {
	samples int
}

type streamTestTTSIn struct {
	sink    func(provider.TTSAudio)
	samples int
	first   bool
}

func (t streamTestTTS) Open(_ context.Context, _ provider.TTSRequest, sink func(provider.TTSAudio)) (provider.TTSInput, error) {
	return &streamTestTTSIn{sink: sink, samples: t.samples, first: true}, nil
}

func (in *streamTestTTSIn) Push(text string, last bool) error {
	if text != "" {
		pcm := make([]int16, in.samples)
		for i := range pcm {
			pcm[i] = 1000
		}
		in.sink(provider.TTSAudio{First: in.first, PCM: pcm})
		in.first = false
	}
	if last {
		in.sink(provider.TTSAudio{Final: true})
	}
	return nil
}

func TestSessionTwoStageBackchannelDuckAndResume(t *testing.T) {
	clk := clock.NewVirtual()
	cfg := experiment.Default()
	cfg.Providers.MockRouteMs = 0
	cfg.Barge.Strategy = arbiter.BargeTwoStage
	cfg.Barge.BoundaryStartMs = 0

	tl := telemetry.NewTimeline()
	var ctrls []PlayoutControl
	s := New(Deps{
		ID:     1,
		Clock:  clk,
		Cfg:    cfg,
		Policy: arbiter.NewFixed(clock.MsToSamples(200)),
		LLM:    &provider.MockLLM{Clock: clk, FirstChunkIn: 5 * time.Millisecond, Reply: "long agent answer"},
		TTS:    &provider.MockTTS{Clock: clk, TTFB: 10 * time.Millisecond, ReplyDurMs: 3000},
		Rec:    tl,
		OnPlayoutControl: func(c PlayoutControl) {
			ctrls = append(ctrls, c)
		},
	})
	s.Start(nil)

	// User speaks 0..300 ms, silence commits at 500 ms, agent starts speaking ~515 ms.
	s.OnVAD(vad.Result{Event: vad.EventSpeechStart, EventTs: 0, Speaking: true})
	clk.Advance(300 * time.Millisecond)
	s.OnVAD(vad.Result{Event: vad.EventSpeechEnd, EventTs: clk.NowSamples()})
	clk.Advance(128 * time.Millisecond)
	s.Tick()
	clk.Advance(100 * time.Millisecond)
	s.Tick()
	clk.Advance(50 * time.Millisecond) // agent now Speaking

	if st := s.Stats().State; st != state.Speaking {
		t.Fatalf("expected Speaking, got %s", st)
	}

	// User says "uh-huh" (backchannel) and finishes speaking during agent speech.
	onsetTs := clk.NowSamples()
	s.OnVAD(vad.Result{Event: vad.EventSpeechStart, EventTs: onsetTs, Speaking: true})
	clk.Advance(96 * time.Millisecond)
	s.Tick()
	if st := s.Stats().State; st != state.InterruptPending {
		t.Fatalf("expected InterruptPending after onset gate, got %s", st)
	}

	clk.Advance(150 * time.Millisecond)
	s.OnVAD(vad.Result{Event: vad.EventSpeechEnd, EventTs: clk.NowSamples(), Speaking: false})
	s.OnASR(provider.ASRResult{Text: "uh-huh", Final: true})
	if st := s.Stats().State; st != state.Speaking {
		t.Fatalf("expected Speaking after backchannel resume, got %s", st)
	}

	if len(ctrls) < 2 || ctrls[0].Action != PlayoutDuck || ctrls[1].Action != PlayoutResume {
		t.Fatalf("expected [duck, resume] playout controls, got %+v", ctrls)
	}
	var sawFiltered, sawCancelled bool
	for _, e := range tl.Events() {
		if e.Type == telemetry.BackchannelFiltered {
			sawFiltered = true
		}
		if e.Type == telemetry.TTSCancelled {
			sawCancelled = true
		}
	}
	if !sawFiltered {
		t.Fatal("expected BackchannelFiltered telemetry event")
	}
	if sawCancelled {
		t.Fatal("backchannel must not trigger TTSCancelled")
	}
}

func TestSessionBargeInEscapeKeywordFlushAndContextTruncation(t *testing.T) {
	clk := clock.NewVirtual()
	cfg := experiment.Default()
	cfg.Providers.MockRouteMs = 0
	cfg.Barge.Strategy = arbiter.BargeTwoStage
	cfg.Barge.BoundaryStartMs = 0

	tl := telemetry.NewTimeline()
	var ctrls []PlayoutControl
	var texts []string
	s := New(Deps{
		ID:          1,
		Clock:       clk,
		Cfg:         cfg,
		Policy:      arbiter.NewFixed(clock.MsToSamples(200)),
		LLM:         streamTestLLM{reply: "First sentence explains the billing details. Second sentence lists all options."},
		STTS:        streamTestTTS{samples: 32000}, // 2000 ms of synthesized audio
		RequireText: true,
		Rec:         tl,
		Out:         func([]int16) {},
		OnText: func(role, text string) {
			texts = append(texts, role+": "+text)
		},
		OnPlayoutControl: func(c PlayoutControl) {
			ctrls = append(ctrls, c)
		},
	})
	s.Start(nil)

	// Turn 1 user utterance
	s.OnVAD(vad.Result{Event: vad.EventSpeechStart, EventTs: 0, Speaking: true})
	s.OnASR(provider.ASRResult{Text: "tell me about billing", Final: true})
	clk.Advance(300 * time.Millisecond)
	s.OnVAD(vad.Result{Event: vad.EventSpeechEnd, EventTs: clk.NowSamples()})
	clk.Advance(128 * time.Millisecond)
	s.Tick()
	clk.Advance(100 * time.Millisecond)
	s.Tick()

	// Pump 50 frames (1000 ms = 16000 samples) -> half of the 2000 ms reply.
	for i := 0; i < 50; i++ {
		clk.Advance(20 * time.Millisecond)
		s.PumpFrame()
	}
	if st := s.Stats().State; st != state.Speaking {
		t.Fatalf("expected Speaking, got %s", st)
	}
	// Report client played 16000 samples (50% of 32000).
	s.OnPlayoutAck(1, 16000)

	// User interrupts with escape keyword "wait"
	onsetTs := clk.NowSamples()
	s.OnVAD(vad.Result{Event: vad.EventSpeechStart, EventTs: onsetTs, Speaking: true})
	clk.Advance(96 * time.Millisecond)
	s.Tick()
	s.OnASR(provider.ASRResult{Text: "wait check my card", Final: false})

	if st := s.Stats().State; st != state.Listening {
		t.Fatalf("expected Listening after escape keyword interrupt, got %s", st)
	}
	// Check flush control was sent
	var sawFlush bool
	for _, c := range ctrls {
		if c.Action == PlayoutFlush && c.FadeOutMs == 10 {
			sawFlush = true
		}
	}
	if !sawFlush {
		t.Fatalf("expected PlayoutFlush(fade_out_ms=10), got %+v", ctrls)
	}
	// Check assistant history was truncated proportionally (~50%) with [interrupted] marker
	hist := s.History()
	if len(hist) != 2 || hist[1].Role != "assistant" {
		t.Fatalf("expected 2 history entries (user + truncated assistant), got %+v", hist)
	}
	if !strings.Contains(hist[1].Content, "[interrupted]") {
		t.Fatalf("expected [interrupted] marker in truncated assistant history, got %q", hist[1].Content)
	}
	if strings.Contains(hist[1].Content, "lists all options") {
		t.Fatalf("unspoken tail should have been truncated, got %q", hist[1].Content)
	}
	// Verify overlap text was promoted to the new user turn without losing opening words!
	if got := s.peekUserTextLocked(); got != "wait check my card" {
		t.Fatalf("promoted overlap text = %q, want %q", got, "wait check my card")
	}
}
