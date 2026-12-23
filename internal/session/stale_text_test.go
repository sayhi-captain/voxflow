package session

import (
	"context"
	"sync"
	"testing"

	"github.com/sayhi-captain/voxflow/internal/arbiter"
	"github.com/sayhi-captain/voxflow/internal/clock"
	"github.com/sayhi-captain/voxflow/internal/experiment"
	"github.com/sayhi-captain/voxflow/internal/provider"
	"github.com/sayhi-captain/voxflow/internal/state"
	"github.com/sayhi-captain/voxflow/internal/telemetry"
	"github.com/sayhi-captain/voxflow/internal/vad"
)

func TestStalePreResumeTextExpiresAfterGrace(t *testing.T) {
	clk := clock.NewVirtual()
	tl := telemetry.NewTimeline()
	cfg := experiment.Default()
	s := New(Deps{
		ID:     1,
		Clock:  clk,
		Cfg:    cfg,
		Policy: arbiter.NewFixed(clock.MsToSamples(500)),
		Rec:    tl,
	})
	s.Start(nil)

	s.mu.Lock()
	s.finals = []string{"hello world"}
	s.speechStartNormText = normalizePrefetchText("hello world")
	s.userSpeaking = true

	// While user is still speaking, stale pre-resume text remains masked even past grace.
	clk.AdvanceToSamples(asrFinalGraceSamples + 100)
	if !s.hasStalePreResumeTextLocked() {
		t.Fatal("expected masking to stay active while userSpeaking=true")
	}

	// User stops speaking at endTs; before grace window elapses, masking stays active.
	s.userSpeaking = false
	s.endTs = clk.NowSamples()
	clk.AdvanceToSamples(s.endTs + asrFinalGraceSamples - 10)
	if !s.hasStalePreResumeTextLocked() {
		t.Fatal("expected masking to stay active before grace window elapses after SpeechEnd")
	}

	// Once grace window elapses after SpeechEnd, masking expires cleanly.
	clk.AdvanceToSamples(s.endTs + asrFinalGraceSamples)
	if s.hasStalePreResumeTextLocked() {
		t.Fatal("expected stale pre-resume text masking to expire after grace window")
	}
	if s.speechStartNormText != "" {
		t.Fatalf("expected cleared speechStartNormText, got %q", s.speechStartNormText)
	}

	// Confirm new ASR words clear masking immediately before grace elapses.
	s.speechStartNormText = normalizePrefetchText("hello world")
	s.endTs = clk.NowSamples()
	s.recordASRTextLocked(provider.ASRResult{Text: "free diving", Final: true}, clk.NowSamples())
	if s.hasStalePreResumeTextLocked() {
		t.Fatal("expected masking to clear when new ASR words arrive")
	}
	s.mu.Unlock()
}

type syncTurnPredictor struct {
	mu   sync.Mutex
	reqs []provider.TurnRequest
	fn   func(provider.TurnRequest) provider.TurnResult
}

func (p *syncTurnPredictor) PredictTurn(_ context.Context, req provider.TurnRequest, sink func(provider.TurnResult)) error {
	p.mu.Lock()
	p.reqs = append(p.reqs, req)
	fn := p.fn
	p.mu.Unlock()
	sink(fn(req))
	return nil
}

func sessionState(s *Session) state.State {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.m.State()
}

func TestInitialEmptyASRHeldBySyncBarrierUntilGrace(t *testing.T) {
	clk := clock.NewVirtual()
	tl := telemetry.NewTimeline()
	cfg := experiment.Default()
	cfg.Endpoint.Arm = arbiter.StrategyDynamicProb
	cfg.Endpoint.TTriggerMs = 100
	policy := arbiter.NewDynamicProb(arbiter.DynamicProbConfig{
		FallbackSamples: clock.MsToSamples(750),
		WMinSamples:     clock.MsToSamples(200),
		WMaxSamples:     clock.MsToSamples(1500),
		PHi:             0.8,
		PLo:             0.3,
	})
	pred := &syncTurnPredictor{fn: func(req provider.TurnRequest) provider.TurnResult {
		return provider.TurnResult{EOUProb: 0.96, AudioProb: 0.96, TextProb: 0.98}
	}}
	s := New(Deps{
		ID:          1,
		Clock:       clk,
		Cfg:         cfg,
		Policy:      policy,
		Predictor:   pred,
		RequireText: true,
		Rec:         tl,
	})
	s.Start(nil)

	s.OnVAD(vad.Result{Event: vad.EventSpeechStart, EventTs: clock.MsToSamples(100)})
	clk.AdvanceToSamples(clock.MsToSamples(500))
	s.OnVAD(vad.Result{Event: vad.EventSpeechEnd, EventTs: clock.MsToSamples(500), SpeechMs: 400})

	// Enter EvaluatingEOU at tTrigger (600 ms); predictor returns high audio_prob=0.96.
	clk.AdvanceToSamples(clock.MsToSamples(600))
	s.Tick()

	// At 700 ms (200 ms after speechEnd), DynamicProb triggers Commit, but ASR has not
	// delivered any text yet: session must enter partialGraceUntil instead of discarding.
	clk.AdvanceToSamples(clock.MsToSamples(700))
	s.Tick()
	if s.Stats().DiscardedEmpty != 0 {
		t.Fatalf("DiscardedEmpty = %d, want 0 while inside initial ASR sync grace", s.Stats().DiscardedEmpty)
	}
	if got := sessionState(s); got != state.EvaluatingEOU {
		t.Fatalf("state = %v, want EvaluatingEOU", got)
	}

	// Delayed ASRFinal arrives at 850 ms (350 ms after speechEnd, within 450 ms grace).
	clk.AdvanceToSamples(clock.MsToSamples(850))
	s.OnASR(provider.ASRResult{Text: "Bye-bye.", Final: true})
	// Next tick commits cleanly with high EOU probability and zero empty discards.
	clk.AdvanceToSamples(clock.MsToSamples(882))
	s.Tick()
	if s.Stats().DiscardedEmpty != 0 {
		t.Fatalf("DiscardedEmpty = %d, want 0 after delayed ASR arrival", s.Stats().DiscardedEmpty)
	}
	if got := sessionState(s); got != state.Thinking {
		t.Fatalf("state = %v, want Thinking after delayed ASR commit", got)
	}
}

func TestPartialGraceExitRunsFinalizedTextReeval(t *testing.T) {
	clk := clock.NewVirtual()
	tl := telemetry.NewTimeline()
	cfg := experiment.Default()
	cfg.Endpoint.Arm = arbiter.StrategyDynamicProb
	cfg.Endpoint.TTriggerMs = 100
	policy := arbiter.NewDynamicProb(arbiter.DynamicProbConfig{
		FallbackSamples: clock.MsToSamples(750),
		WMinSamples:     clock.MsToSamples(200),
		WMaxSamples:     clock.MsToSamples(1500),
		PHi:             0.8,
		PLo:             0.3,
	})
	pred := &syncTurnPredictor{fn: func(req provider.TurnRequest) provider.TurnResult {
		if req.HasCachedAudioProb {
			// Finalized text "Ok. Why..." is incomplete -> low text_prob pulls EOU below PLo.
			return provider.TurnResult{EOUProb: 0.20, AudioProb: req.CachedAudioProb, TextProb: 0.05}
		}
		// Initial prediction ran on unfinalized partial -> audio-only high prob.
		return provider.TurnResult{EOUProb: 0.85, AudioProb: 0.85, TextProb: 0}
	}}
	s := New(Deps{
		ID:          1,
		Clock:       clk,
		Cfg:         cfg,
		Policy:      policy,
		Predictor:   pred,
		RequireText: true,
		Rec:         tl,
	})
	s.Start(nil)

	s.OnVAD(vad.Result{Event: vad.EventSpeechStart, EventTs: clock.MsToSamples(100)})
	s.OnASR(provider.ASRResult{Text: "Ok. Why", Final: false})
	clk.AdvanceToSamples(clock.MsToSamples(500))
	s.OnVAD(vad.Result{Event: vad.EventSpeechEnd, EventTs: clock.MsToSamples(500), SpeechMs: 400})

	// Enter EvaluatingEOU at 600 ms -> initial prediction runs with TextUnfinalized=true, EOU=0.85.
	clk.AdvanceToSamples(clock.MsToSamples(600))
	s.Tick()

	// At 700 ms (200 ms silence), Policy commits, but s.interim != "" holds commit in partialGraceUntil.
	clk.AdvanceToSamples(clock.MsToSamples(700))
	s.Tick()
	if got := sessionState(s); got != state.EvaluatingEOU {
		t.Fatalf("state = %v, want EvaluatingEOU during partial grace", got)
	}

	// ASRFinal arrives with incomplete phrase: must run cached-audio text_prob re-eval
	// instead of immediately committing, extending the silence window to WMax (1500 ms).
	clk.AdvanceToSamples(clock.MsToSamples(760))
	s.OnASR(provider.ASRResult{Text: "Ok. Why...", Final: true})
	if got := sessionState(s); got != state.EvaluatingEOU {
		t.Fatalf("state = %v, want EvaluatingEOU after incomplete finalized text re-eval", got)
	}
	clk.AdvanceToSamples(clock.MsToSamples(900))
	s.Tick()
	if got := sessionState(s); got != state.EvaluatingEOU {
		t.Fatalf("committed prematurely at 400 ms silence despite low text_prob; state = %v", got)
	}

	pred.mu.Lock()
	nReqs := len(pred.reqs)
	var sawCached bool
	for _, r := range pred.reqs {
		if r.HasCachedAudioProb && !r.TextUnfinalized && r.UserText == "Ok. Why..." {
			sawCached = true
		}
	}
	pred.mu.Unlock()
	if nReqs < 2 || !sawCached {
		t.Fatalf("expected finalized text_prob re-eval with HasCachedAudioProb=true, reqs=%d sawCached=%v", nReqs, sawCached)
	}
}
