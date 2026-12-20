package session

import (
	"bytes"
	"context"
	"errors"
	"log/slog"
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

type fakeTurnPredictor struct {
	mu   sync.Mutex
	reqs []provider.TurnRequest
	sink func(provider.TurnResult)
}

func (p *fakeTurnPredictor) PredictTurn(_ context.Context, req provider.TurnRequest, sink func(provider.TurnResult)) error {
	p.mu.Lock()
	p.reqs = append(p.reqs, req)
	p.sink = sink
	p.mu.Unlock()
	return nil
}

func (p *fakeTurnPredictor) deliver(res provider.TurnResult) {
	p.mu.Lock()
	sink := p.sink
	p.mu.Unlock()
	if sink != nil {
		sink(res)
	}
}

type prefetchRig struct {
	*rig
	llm        *fakeLLM
	tts        *fakeSTTS
	pred       *fakeTurnPredictor
	frames     [][]int16
	texts      [][2]string
	textDeltas [][2]string
	logBuf     bytes.Buffer
}

func newPrefetchRig(t *testing.T, enablePrefetch bool, pPrefetch float64) *prefetchRig {
	t.Helper()
	cfg := experiment.Default()
	cfg.Providers.MockRouteMs = 0
	cfg.Endpoint.Arm = experiment.ArmDynamicProb
	cfg.Endpoint.TTriggerMs = 128
	cfg.Endpoint.WMinMs = 200
	cfg.Endpoint.WMaxMs = 1200
	cfg.Endpoint.PHi = 0.85
	cfg.Endpoint.PLo = 0.35
	if pPrefetch > 0 {
		cfg.Endpoint.PPrefetch = pPrefetch
	}
	if err := cfg.Validate(); err != nil {
		t.Fatal(err)
	}
	clk := clock.NewVirtual()
	tl := telemetry.NewTimeline()
	pr := &prefetchRig{
		llm:  &fakeLLM{},
		tts:  &fakeSTTS{},
		pred: &fakeTurnPredictor{},
	}
	pol := arbiter.NewDynamicProb(arbiter.DynamicProbConfig{
		WMinSamples:      clock.MsToSamples(int64(cfg.Endpoint.WMinMs)),
		WMaxSamples:      clock.MsToSamples(int64(cfg.Endpoint.WMaxMs)),
		WMaxDigitSamples: clock.MsToSamples(int64(cfg.Endpoint.WMaxDigitMs)),
		PHi:              cfg.Endpoint.PHi,
		PLo:              cfg.Endpoint.PLo,
	})
	logger := slog.New(slog.NewTextHandler(&pr.logBuf, &slog.HandlerOptions{Level: slog.LevelDebug}))
	s := New(Deps{
		ID:             1,
		Clock:          clk,
		Cfg:            cfg,
		Policy:         pol,
		Predictor:      pr.pred,
		LLM:            pr.llm,
		STTS:           pr.tts,
		System:         "be brief",
		RequireText:    true,
		EnablePrefetch: enablePrefetch,
		Log:            logger,
		Out: func(f []int16) {
			pr.frames = append(pr.frames, append([]int16(nil), f...))
		},
		OnText:      func(role, text string) { pr.texts = append(pr.texts, [2]string{role, text}) },
		OnTextDelta: func(role, delta string) { pr.textDeltas = append(pr.textDeltas, [2]string{role, delta}) },
		Rec:         tl,
	})
	s.Start(nil)
	pr.rig = &rig{clk: clk, tl: tl, s: s, cfg: cfg}
	return pr
}

// enterEvaluatingEOU speaks text from [0, 16000) and advances past t_trigger so
// PredictTurn is dispatched and session is in EvaluatingEOU.
func (pr *prefetchRig) enterEvaluatingEOU(text string) {
	pr.speechStart(0)
	pr.s.OnASR(provider.ASRResult{Text: text, Final: true})
	pr.speechEnd(16000)
	// Advance past t_trigger (128ms = 2048 samples -> 4 blocks = 2048 samples).
	pr.run(16000 + clock.MsToSamples(128) + blk)
}

func TestSpeculativePrefetchHitFlushesImmediatelyAndLogs(t *testing.T) {
	pr := newPrefetchRig(t, true, 0.6)
	pr.enterEvaluatingEOU("What is the weather today?")

	if pr.s.Stats().State != state.EvaluatingEOU {
		t.Fatalf("state = %s, want EvaluatingEOU", pr.s.Stats().State)
	}
	if pr.llm.calls() != 0 {
		t.Fatalf("LLM called before TurnEvaluated: %d", pr.llm.calls())
	}

	// Prediction between PPrefetch (0.6) and PHi (0.85): triggers speculative prefetch,
	// does NOT commit yet.
	pr.pred.deliver(provider.TurnResult{EOUProb: 0.72, AudioProb: 0.72})

	if pr.llm.calls() != 1 {
		t.Fatalf("LLM calls = %d, want 1 (speculative prefetch)", pr.llm.calls())
	}
	if pr.s.Stats().State != state.EvaluatingEOU {
		t.Fatalf("state = %s, want EvaluatingEOU during prefetch", pr.s.Stats().State)
	}
	req := pr.llm.last()
	if req.Tags.GenID != 0 {
		t.Fatalf("speculative req GenID = %d, want 0", req.Tags.GenID)
	}
	if len(req.History) != 1 || req.History[0].Role != "user" || req.History[0].Content != "What is the weather today?" {
		t.Fatalf("speculative req History = %+v", req.History)
	}

	// Stream deltas into the speculative sink BEFORE commit: strictly side-effect-free.
	pr.llm.sink(provider.LLMChunk{Text: "It is sunny today. "})
	pr.llm.sink(provider.LLMChunk{Text: "Enjoy the weather!"})
	pr.llm.sink(provider.LLMChunk{Final: true})

	if pr.tts.opens != 0 || len(pr.tts.texts()) != 0 {
		t.Fatalf("side effect before commit: tts opens=%d pushes=%v", pr.tts.opens, pr.tts.texts())
	}
	if len(pr.s.History()) != 0 {
		t.Fatalf("side effect before commit: s.hist mutated: %+v", pr.s.History())
	}
	if len(pr.textDeltas) != 0 || len(pr.texts) != 0 {
		t.Fatalf("side effect before commit: texts=%v deltas=%v", pr.texts, pr.textDeltas)
	}

	// Advance clock by 200ms so saved_ms > 0, then trigger commit via w_max or high EOU prob.
	pr.run(pr.clk.NowSamples() + clock.MsToSamples(1200))

	if pr.s.Stats().State != state.Thinking {
		t.Fatalf("state = %s, want Thinking after commit", pr.s.Stats().State)
	}
	// Must NOT have started a second LLM call.
	if pr.llm.calls() != 1 {
		t.Fatalf("LLM calls after commit = %d, want 1 (adopted prefetch)", pr.llm.calls())
	}
	// Buffered chunks must be flushed immediately to TTS!
	got := pr.tts.texts()
	want := []push{{"It is sunny today.", false}, {"Enjoy the weather!", false}, {"", true}}
	if len(got) != len(want) {
		t.Fatalf("tts pushes = %v, want %v", got, want)
	}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("push %d = %v, want %v", i, got[i], want[i])
		}
	}
	if len(pr.textDeltas) == 0 {
		t.Fatal("expected OnTextDelta to fire once adopted on commit")
	}

	// Finish playback to emit turn_summary.
	pr.tts.sink(provider.TTSAudio{First: true, PCM: pcm(640, 5)})
	pr.tts.sink(provider.TTSAudio{Final: true})
	pr.s.PumpFrame()
	pr.s.PumpFrame()
	pr.s.PumpFrame()

	logs := pr.logBuf.String()
	if !strings.Contains(logs, "msg=turn_committed") || !strings.Contains(logs, "speculative_hit=true") || !strings.Contains(logs, "speculative_saved_ms=") {
		t.Fatalf("turn_committed missing speculative fields:\n%s", logs)
	}
	// Verify turn_summary also logs speculative_hit=true and speculative_saved_ms.
	var foundSummary bool
	for _, line := range strings.Split(logs, "\n") {
		if strings.Contains(line, "msg=turn_summary") {
			foundSummary = true
			if !strings.Contains(line, "speculative_hit=true") || !strings.Contains(line, "speculative_saved_ms=") {
				t.Fatalf("turn_summary missing speculative fields: %s", line)
			}
		}
	}
	if !foundSummary {
		t.Fatalf("missing turn_summary log:\n%s", logs)
	}
}

func TestSpeculativePrefetchHitWithNormalizedTextAndInFlightStream(t *testing.T) {
	pr := newPrefetchRig(t, true, 0.6)
	pr.speechStart(0)
	pr.s.OnASR(provider.ASRResult{Text: "  hello   world  ", Final: false})
	pr.speechEnd(16000)
	pr.run(16000 + clock.MsToSamples(128) + blk)

	// Start speculative prefetch on partial "  hello   world  ".
	pr.pred.deliver(provider.TurnResult{EOUProb: 0.70, AudioProb: 0.70})
	if pr.llm.calls() != 1 {
		t.Fatalf("LLM calls = %d, want 1", pr.llm.calls())
	}
	// First chunk arrives before commit; stream stays open (not Final yet).
	pr.llm.sink(provider.LLMChunk{Text: "Hello there. "})

	// Final ASR arrives with normalized-equivalent text plus trailing punctuation.
	pr.s.OnASR(provider.ASRResult{Text: "Hello, world!", Final: true})

	// Commit now.
	pr.run(pr.clk.NowSamples() + clock.MsToSamples(1200))
	if pr.llm.calls() != 1 {
		t.Fatalf("LLM calls = %d, want 1 (normalized match should adopt)", pr.llm.calls())
	}
	// First chunk flushed immediately on commit.
	if got := pr.tts.texts(); len(got) != 1 || got[0].text != "Hello there." {
		t.Fatalf("pushes after commit = %v, want [Hello there.]", got)
	}

	// Remaining chunks arrive AFTER commit via the same adopted stream!
	pr.llm.sink(provider.LLMChunk{Text: "How can I help?"})
	pr.llm.sink(provider.LLMChunk{Final: true})

	want := []push{{"Hello there.", false}, {"How can I help?", false}, {"", true}}
	got := pr.tts.texts()
	if len(got) != len(want) {
		t.Fatalf("pushes = %v, want %v", got, want)
	}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("push %d = %v, want %v", i, got[i], want[i])
		}
	}
}

func TestSpeculativePrefetchMissOnDivergedTextCancelsCleanly(t *testing.T) {
	pr := newPrefetchRig(t, true, 0.6)
	pr.speechStart(0)
	pr.s.OnASR(provider.ASRResult{Text: "check my order", Final: false})
	pr.speechEnd(16000)
	pr.run(16000 + clock.MsToSamples(128) + blk)

	pr.pred.deliver(provider.TurnResult{EOUProb: 0.70, AudioProb: 0.70})
	if pr.llm.calls() != 1 {
		t.Fatalf("LLM calls = %d, want 1", pr.llm.calls())
	}
	specCtx := pr.llm.ctx
	specSink := pr.llm.sink
	specSink(provider.LLMChunk{Text: "Checking order. "})

	// ASR final diverges from prefetched text.
	pr.s.OnASR(provider.ASRResult{Text: "check my order number 1234", Final: true})
	if specCtx.Err() == nil {
		t.Fatal("diverged ASR final should cancel speculative context")
	}
	// Late chunk on cancelled speculative sink must be ignored.
	specSink(provider.LLMChunk{Text: "stale text", Final: true})
	if len(pr.tts.texts()) != 0 {
		t.Fatalf("cancelled speculative stream pushed to TTS: %v", pr.tts.texts())
	}

	// Commit with the diverged text -> must start a fresh LLM call.
	pr.run(pr.clk.NowSamples() + clock.MsToSamples(1200))
	if pr.llm.calls() != 2 {
		t.Fatalf("LLM calls = %d, want 2 (fresh call after miss)", pr.llm.calls())
	}
	if pr.llm.last().UserText != "check my order number 1234" {
		t.Fatalf("committed UserText = %q", pr.llm.last().UserText)
	}
	if strings.Contains(pr.logBuf.String(), "speculative_hit=true") {
		t.Fatalf("unexpected speculative_hit=true on diverged miss:\n%s", pr.logBuf.String())
	}
}

func TestSpeculativePrefetchCancelledOnSpeechResumed(t *testing.T) {
	pr := newPrefetchRig(t, true, 0.6)
	pr.enterEvaluatingEOU("I want to")

	pr.pred.deliver(provider.TurnResult{EOUProb: 0.68, AudioProb: 0.68})
	if pr.llm.calls() != 1 {
		t.Fatalf("LLM calls = %d, want 1", pr.llm.calls())
	}
	specCtx := pr.llm.ctx
	specSink := pr.llm.sink
	specSink(provider.LLMChunk{Text: "Sure, what would you like? "})

	// User resumes speaking -> SpeechResumed cancels speculative stream with zero side effects.
	pr.speechStart(pr.clk.NowSamples())
	if pr.s.Stats().State != state.Listening {
		t.Fatalf("state = %s, want Listening", pr.s.Stats().State)
	}
	if specCtx.Err() == nil {
		t.Fatal("SpeechResumed must cancel speculative LLM context")
	}
	specSink(provider.LLMChunk{Text: "more stale", Final: true})
	if pr.tts.opens != 0 || len(pr.tts.texts()) != 0 || len(pr.s.History()) != 0 || len(pr.textDeltas) != 0 {
		t.Fatalf("side effects after SpeechResumed cancel: opens=%d pushes=%v hist=%v deltas=%v",
			pr.tts.opens, pr.tts.texts(), pr.s.History(), pr.textDeltas)
	}
}

func TestSpeculativePrefetchErrorFallsBackCleanly(t *testing.T) {
	pr := newPrefetchRig(t, true, 0.6)
	pr.enterEvaluatingEOU("hello there")

	pr.pred.deliver(provider.TurnResult{EOUProb: 0.70, AudioProb: 0.70})
	if pr.llm.calls() != 1 {
		t.Fatalf("LLM calls = %d, want 1", pr.llm.calls())
	}
	// Speculative stream errors before commit: must NOT degrade or abort the turn.
	pr.llm.sink(provider.LLMChunk{Err: errors.New("upstream 503")})
	if pr.s.Stats().State != state.EvaluatingEOU {
		t.Fatalf("state = %s, want EvaluatingEOU after speculative error", pr.s.Stats().State)
	}

	// On commit, falls back to a fresh normal LLM call.
	pr.run(pr.clk.NowSamples() + clock.MsToSamples(1200))
	if pr.llm.calls() != 2 {
		t.Fatalf("LLM calls = %d, want 2 (fallback after prefetch error)", pr.llm.calls())
	}
	if strings.Contains(pr.logBuf.String(), "speculative_hit=true") {
		t.Fatalf("unexpected speculative_hit=true after prefetch error:\n%s", pr.logBuf.String())
	}
}

func TestSpeculativePrefetchDisabledOrBelowThreshold(t *testing.T) {
	// Disabled
	prOff := newPrefetchRig(t, false, 0.6)
	prOff.enterEvaluatingEOU("hello")
	prOff.pred.deliver(provider.TurnResult{EOUProb: 0.75, AudioProb: 0.75})
	if prOff.llm.calls() != 0 {
		t.Fatalf("LLM called when EnablePrefetch=false: %d", prOff.llm.calls())
	}

	// Enabled, but below PPrefetch
	prLow := newPrefetchRig(t, true, 0.6)
	prLow.enterEvaluatingEOU("hello")
	prLow.pred.deliver(provider.TurnResult{EOUProb: 0.59, AudioProb: 0.59})
	if prLow.llm.calls() != 0 {
		t.Fatalf("LLM called below PPrefetch (0.59 < 0.60): %d", prLow.llm.calls())
	}
}

func TestSpeculativePrefetchConcurrentStreamAndCommitRaceFree(t *testing.T) {
	pr := newPrefetchRig(t, true, 0.6)
	pr.enterEvaluatingEOU("tell me a story")
	pr.pred.deliver(provider.TurnResult{EOUProb: 0.72, AudioProb: 0.72})
	if pr.llm.calls() != 1 {
		t.Fatalf("LLM calls = %d, want 1", pr.llm.calls())
	}
	sink := pr.llm.sink
	done := make(chan struct{})
	go func() {
		defer close(done)
		chunks := []string{"Once upon a time, ", "there was a fast voice agent. ", "It responded smoothly."}
		for _, ch := range chunks {
			sink(provider.LLMChunk{Text: ch})
			time.Sleep(time.Millisecond)
		}
		sink(provider.LLMChunk{Final: true})
	}()

	time.Sleep(time.Millisecond)
	pr.run(pr.clk.NowSamples() + clock.MsToSamples(1200))
	<-done

	got := pr.tts.texts()
	if len(got) == 0 || !got[len(got)-1].last {
		t.Fatalf("expected final TTS push after concurrent adoption, got %v", got)
	}
	var joined strings.Builder
	for _, p := range got {
		if p.text != "" {
			if joined.Len() > 0 {
				joined.WriteByte(' ')
			}
			joined.WriteString(p.text)
		}
	}
	want := "Once upon a time, there was a fast voice agent. It responded smoothly."
	if joined.String() != want {
		t.Fatalf("joined TTS text = %q, want %q (ordering must be preserved)", joined.String(), want)
	}
}

func TestSpeculativePrefetchBriefSingleUnitRequiresHigherConfidence(t *testing.T) {
	pr := newPrefetchRig(t, true, 0.6)
	pr.enterEvaluatingEOU("OK.")

	// 0.72 exceeds PPrefetch (0.60) but is below briefSingleUnitPrefetchThreshold (0.80):
	// must NOT fire a wasted speculative LLM call on brief single-unit pauses.
	pr.pred.deliver(provider.TurnResult{EOUProb: 0.72, AudioProb: 0.72})
	if pr.llm.calls() != 0 {
		t.Fatalf("LLM calls = %d, want 0 for brief single-unit utterance below 0.80", pr.llm.calls())
	}

	// Same check for CJK single-unit utterance at 0.72 vs 0.82.
	prZH := newPrefetchRig(t, true, 0.6)
	prZH.enterEvaluatingEOU("好的")
	prZH.pred.deliver(provider.TurnResult{EOUProb: 0.72, AudioProb: 0.72})
	if prZH.llm.calls() != 0 {
		t.Fatalf("ZH LLM calls = %d, want 0 at 0.72", prZH.llm.calls())
	}

	prHigh := newPrefetchRig(t, true, 0.6)
	prHigh.enterEvaluatingEOU("OK.")
	prHigh.pred.deliver(provider.TurnResult{EOUProb: 0.82, AudioProb: 0.82})
	if prHigh.llm.calls() != 1 {
		t.Fatalf("LLM calls = %d, want 1 when brief single-unit EOU prob >= 0.80", prHigh.llm.calls())
	}
}

func TestEvaluatingEOUPartialUpdateCancelsStalePrefetchAndReevaluates(t *testing.T) {
	pr := newPrefetchRig(t, true, 0.6)
	pr.speechStart(0)
	pr.s.OnASR(provider.ASRResult{Text: "Yeah, the freediving", Final: false})
	pr.speechEnd(16000)
	pr.run(16000 + clock.MsToSamples(128) + blk)

	// First prediction returns moderate prob -> starts prefetch on "Yeah, the freediving".
	pr.pred.deliver(provider.TurnResult{EOUProb: 0.65, AudioProb: 0.90})
	if pr.llm.calls() != 1 {
		t.Fatalf("LLM calls = %d, want 1", pr.llm.calls())
	}

	// Streaming ASR partial expands the utterance BEFORE is_final arrives:
	// must cancel stale prefetch and trigger text-only re-evaluation reusing audio_prob=0.90.
	pr.s.OnASR(provider.ASRResult{Text: "Yeah, the freediving in the open sea", Final: false})
	pr.pred.mu.Lock()
	reqCount := len(pr.pred.reqs)
	var lastReq provider.TurnRequest
	if reqCount > 0 {
		lastReq = pr.pred.reqs[reqCount-1]
	}
	pr.pred.mu.Unlock()
	if reqCount != 2 {
		t.Fatalf("PredictTurn calls = %d, want 2 (initial + partial text re-eval)", reqCount)
	}
	if !lastReq.HasCachedAudioProb || lastReq.CachedAudioProb != 0.90 {
		t.Fatalf("partial re-eval did not reuse cached audio_prob: %+v", lastReq)
	}
	if lastReq.UserText != "Yeah, the freediving in the open sea" {
		t.Fatalf("partial re-eval UserText = %q", lastReq.UserText)
	}

	// Second prediction confirms high EOU -> starts fresh prefetch for updated text.
	pr.pred.deliver(provider.TurnResult{EOUProb: 0.92, AudioProb: 0.90, TextProb: 0.93})
	if pr.llm.calls() != 2 {
		t.Fatalf("LLM calls = %d, want 2 (stale cancelled + fresh prefetch)", pr.llm.calls())
	}
}

func TestSpeculativePrefetchBlockedOnLowAudioProbAndBriefPartial(t *testing.T) {
	// Low audio_prob (< 0.40) must block speculative prefetch even if fused eou_prob >= PPrefetch.
	prLowAudio := newPrefetchRig(t, true, 0.6)
	prLowAudio.enterEvaluatingEOU("Yeah, nice to meet you.")
	prLowAudio.pred.deliver(provider.TurnResult{EOUProb: 0.68, AudioProb: 0.23})
	if prLowAudio.llm.calls() != 0 {
		t.Fatalf("LLM prefetched despite low audio_prob=0.23: calls=%d", prLowAudio.llm.calls())
	}

	// Brief unfinalized partial (e.g. "Right.") must wait for ASRFinal before prefetching.
	prBrief := newPrefetchRig(t, true, 0.6)
	prBrief.speechStart(0)
	prBrief.s.OnASR(provider.ASRResult{Text: "Right.", Final: false})
	prBrief.speechEnd(clock.MsToSamples(200))
	prBrief.run(clock.MsToSamples(400))
	prBrief.pred.deliver(provider.TurnResult{EOUProb: 0.93, AudioProb: 0.95})
	if prBrief.llm.calls() != 0 {
		t.Fatalf("LLM prefetched on brief unfinalized partial: calls=%d", prBrief.llm.calls())
	}
}
