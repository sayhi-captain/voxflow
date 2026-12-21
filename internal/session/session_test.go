package session

import (
	"bytes"
	"context"
	"errors"
	"log/slog"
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

const blk = 512

type rig struct {
	clk *clock.Virtual
	tl  *telemetry.Timeline
	s   *Session
	cfg experiment.Config
	now int64 // samples, always a multiple of blk
}

func newRig(t *testing.T, mut func(*experiment.Config)) *rig {
	t.Helper()
	cfg := experiment.Default()
	if mut != nil {
		mut(&cfg)
	}
	if err := cfg.Validate(); err != nil {
		t.Fatal(err)
	}
	clk := clock.NewVirtual()
	tl := telemetry.NewTimeline()
	p := cfg.Providers
	s := New(Deps{
		ID: 1, Clock: clk, Cfg: cfg,
		Policy: arbiter.NewFixed(clock.MsToSamples(int64(cfg.Endpoint.FixedSilenceMs))),
		LLM:    &provider.MockLLM{Clock: clk, FirstChunkIn: time.Duration(p.MockLLMFirstChunkMs) * time.Millisecond, Reply: "ok"},
		TTS:    &provider.MockTTS{Clock: clk, TTFB: time.Duration(p.MockTTSFirstAudioMs) * time.Millisecond, ReplyDurMs: p.MockReplyDurationMs},
		ASR:    provider.NewNullASR(),
		Rec:    tl,
	})
	s.Start(nil)
	return &rig{clk: clk, tl: tl, s: s, cfg: cfg}
}

// run advances tick by tick (32 ms) until sample position `to`.
func (r *rig) run(to int64) {
	for r.now+blk <= to {
		r.now += blk
		r.clk.AdvanceToSamples(r.now)
		r.s.Tick()
	}
}

// speech feeds a SpeechStart at ts (called at the block containing ts).
func (r *rig) speechStart(ts int64) {
	r.run(ts - ts%blk + blk)
	r.s.OnVAD(vad.Result{Session: 1, PtsSamples: r.now - blk, Event: vad.EventSpeechStart, EventTs: ts})
}

func (r *rig) speechEnd(acousticEnd int64) {
	decided := acousticEnd - acousticEnd%blk + 2*blk // 64 ms hangover, block aligned
	r.run(decided)
	r.s.OnVAD(vad.Result{Session: 1, PtsSamples: r.now - blk, Event: vad.EventSpeechEnd, EventTs: acousticEnd})
}

func (r *rig) first(typ telemetry.EventType) (telemetry.Event, bool) {
	for _, e := range r.tl.Events() {
		if e.Type == typ {
			return e, true
		}
	}
	return telemetry.Event{}, false
}

func TestFixed500TimelineAndStages(t *testing.T) {
	r := newRig(t, nil)
	r.speechStart(0)
	r.speechEnd(16000) // 1.0 s of speech, acoustic end at 16000 (block aligned: 31.25 blocks)
	r.run(16000 + 8000 + 4000)

	commit, ok := r.first(telemetry.TurnCommitted)
	if !ok {
		t.Fatal("no TurnCommitted")
	}
	// Commit happens on the first 32 ms tick where silence >= 500 ms.
	wantCommit := int64(0)
	for ts := int64(blk); ; ts += blk {
		if ts-16000 >= 8000 {
			wantCommit = ts
			break
		}
	}
	if commit.TsSamples != wantCommit {
		t.Fatalf("commit ts = %d, want %d", commit.TsSamples, wantCommit)
	}
	if want := clock.SamplesToMs(wantCommit - 16000); commit.LatencyMs != want {
		t.Fatalf("S1 = %v, want %v", commit.LatencyMs, want)
	}

	audioEv, ok := r.first(telemetry.TTSFirstAudio)
	if !ok {
		t.Fatal("no TTSFirstAudio")
	}
	// route 10 + llm 5 + tts 10 = 25 ms = 400 samples after commit.
	if audioEv.TsSamples != wantCommit+400 {
		t.Fatalf("first audio at %d, want %d", audioEv.TsSamples, wantCommit+400)
	}
	st := audioEv.Payload
	if st["s3_route_ms"].(float64) != 10 || st["s4_generate_ms"].(float64) != 5 || st["s5_synth_ms"].(float64) != 10 {
		t.Fatalf("stages = %v", st)
	}
	total := clock.SamplesToMs(wantCommit + 400 - 16000)
	if audioEv.LatencyMs != total {
		t.Fatalf("server latency = %v, want %v", audioEv.LatencyMs, total)
	}
	if got := r.s.Stats().State; got != state.Speaking {
		t.Fatalf("state = %s, want Speaking", got)
	}

	// Reply plays 1500 ms, then the next user turn opens.
	r.run(wantCommit + 400 + 24000 + blk)
	if _, ok := r.first(telemetry.TTSCompleted); !ok {
		t.Fatal("no TTSCompleted")
	}
	if got := r.s.Stats(); got.State != state.Listening || got.Turn != 2 {
		t.Fatalf("after reply: %+v, want Listening turn 2", got)
	}
}

func TestLateContinuationReopensSameTurn(t *testing.T) {
	// A late continuation needs generation slower than one 32 ms VAD tick
	// (the cold-LLM path); with the 25 ms fast path, audio is out before the
	// next tick can even report that the user resumed.
	r := newRig(t, func(c *experiment.Config) { c.Providers.MockLLMFirstChunkMs = 200 })
	r.speechStart(0)
	r.speechEnd(16000)
	r.run(16000 + 8000 + blk) // commit has fired, first audio (220 ms later) has not
	commit, ok := r.first(telemetry.TurnCommitted)
	if !ok {
		t.Fatal("no commit")
	}
	// User resumes 10 ms after commit, before any audio.
	r.speechStart(commit.TsSamples + 160)
	if _, ok := r.first(telemetry.TTSCancelled); !ok {
		t.Fatal("generation not cancelled on late continuation")
	}
	cancel, _ := r.first(telemetry.TTSCancelled)
	if cancel.Payload["reason"] != "late_continuation" || cancel.TurnID != 1 {
		t.Fatalf("cancel = %+v", cancel)
	}
	if got := r.s.Stats(); got.State != state.Listening || got.Turn != 1 {
		t.Fatalf("stats = %+v, want Listening on the SAME turn 1", got)
	}
	// Even past the original first-audio time nothing plays.
	r.run(r.now + 4000)
	if _, ok := r.first(telemetry.TTSFirstAudio); ok {
		t.Fatal("audio emitted for a cancelled generation")
	}
	if got := r.s.Stats(); got.StaleAgent != 0 {
		t.Fatalf("StaleAgent = %d; timers should be stopped, not left to be dropped", got.StaleAgent)
	}
	// User finishes the continuation; a fresh generation answers, same turn.
	end := r.now - r.now%blk
	r.speechEnd(end)
	r.run(end + 8000 + 4000)
	n := 0
	for _, e := range r.tl.Events() {
		if e.Type == telemetry.TTSFirstAudio {
			n++
			if e.TurnID != 1 {
				t.Fatalf("answer on turn %d, want 1", e.TurnID)
			}
		}
	}
	if n != 1 {
		t.Fatalf("TTSFirstAudio count = %d, want 1", n)
	}
}

func TestSpeechResumingDuringEvaluationCancelsCommit(t *testing.T) {
	r := newRig(t, nil)
	r.speechStart(0)
	r.speechEnd(8000)
	r.run(8000 + 4*blk + 2*blk) // past t_trigger (128 ms), before 500 ms
	if r.s.Stats().State != state.EvaluatingEOU {
		t.Fatalf("state = %s, want EvaluatingEOU", r.s.Stats().State)
	}
	r.speechStart(r.now)
	if r.s.Stats().State != state.Listening {
		t.Fatalf("state = %s, want Listening", r.s.Stats().State)
	}
	r.run(r.now + 8000)
	if _, ok := r.first(telemetry.TurnCommitted); ok {
		t.Fatal("committed while user was speaking")
	}
}

func TestNoSpeechTimeout(t *testing.T) {
	r := newRig(t, func(c *experiment.Config) { c.Endpoint.NoSpeechTimeoutMs = 2000 })
	r.run(clock.MsToSamples(2000) + 2*blk)
	if _, ok := r.first(telemetry.UserSilenceTimeout); !ok {
		t.Fatal("no UserSilenceTimeout")
	}
	c, ok := r.first(telemetry.TurnCommitted)
	if !ok || c.Payload["reason"] != "no_speech" {
		t.Fatalf("commit = %+v ok=%v", c, ok)
	}
}

func TestCloseIsIdempotentAndStopsTimers(t *testing.T) {
	r := newRig(t, nil)
	r.speechStart(0)
	r.speechEnd(16000)
	r.run(16000 + 8000 + blk) // commit pending route timer
	r.s.Close()
	r.s.Close()
	r.run(r.now + 8000)
	if got := telemetry.Count(r.tl.Events(), telemetry.SessionEnded); got != 1 {
		t.Fatalf("SessionEnded = %d, want 1", got)
	}
	if _, ok := r.first(telemetry.TTSFirstAudio); ok {
		t.Fatal("audio after hangup")
	}
	if got := r.s.Stats().State; got != state.Closing {
		t.Fatalf("state = %s", got)
	}
}

func TestSpeechDuringAgentCarriesOverToNextTurn(t *testing.T) {
	// Phase 0 has no barge-in: user speech during playback does not cancel it,
	// but the speech is answered once the agent finishes.
	r := newRig(t, nil)
	r.speechStart(0)
	r.speechEnd(16000)
	r.run(16000 + 8000 + 800) // agent is Speaking
	if r.s.Stats().State != state.Speaking {
		t.Fatalf("state = %s", r.s.Stats().State)
	}
	r.speechStart(r.now)
	r.speechEnd(r.now + 8000)
	r.run(r.now + 80000) // long enough for TTS to finish and a second reply
	if got := telemetry.Count(r.tl.Events(), telemetry.TTSCancelled); got != 0 {
		t.Fatalf("agent audio cancelled %d times without barge-in support", got)
	}
	n := telemetry.Count(r.tl.Events(), telemetry.TTSFirstAudio)
	if n != 2 {
		t.Fatalf("replies = %d, want 2 (second answers the carried-over speech)", n)
	}
}

func TestAsyncTurnPredictorUpdatesDynamicProb(t *testing.T) {
	t.Run("low_prob_extends_to_wmax", func(t *testing.T) {
		cfg := experiment.Default()
		cfg.Endpoint.Arm = experiment.ArmDynamicProb
		clk := clock.NewVirtual()
		tl := telemetry.NewTimeline()
		pred := &provider.MockTurnPredictor{
			Clock:   clk,
			Latency: 40 * time.Millisecond,
			Prob:    0.1, // <= p_lo (0.3) -> w_max (1500 ms)
		}
		policy := arbiter.NewDynamicProb(arbiter.DynamicProbConfig{
			FallbackSamples: clock.MsToSamples(int64(cfg.Endpoint.FixedSilenceMs)),
			WMinSamples:     clock.MsToSamples(int64(cfg.Endpoint.WMinMs)),
			WMaxSamples:     clock.MsToSamples(int64(cfg.Endpoint.WMaxMs)),
			PHi:             cfg.Endpoint.PHi,
			PLo:             cfg.Endpoint.PLo,
		})
		s := New(Deps{
			ID: 1, Clock: clk, Cfg: cfg, Policy: policy,
			ASR:       provider.NewNullASR(),
			Predictor: pred,
			LLM:       &provider.MockLLM{Clock: clk, FirstChunkIn: 5 * time.Millisecond, Reply: "ok"},
			TTS:       &provider.MockTTS{Clock: clk, TTFB: 10 * time.Millisecond, ReplyDurMs: 500},
			Rec:       tl,
		})
		s.Start(nil)
		r := &rig{clk: clk, tl: tl, s: s, cfg: cfg}
		r.speechStart(0)
		r.speechEnd(16000)
		r.run(16000 + clock.MsToSamples(1000)) // past 500 ms fallback, before 1500 ms wMax
		if _, ok := r.first(telemetry.TurnCommitted); ok {
			t.Fatal("committed early despite low EOU prob")
		}
		if ev, ok := r.first(telemetry.TurnEvaluated); !ok || ev.Payload["eou_prob"] != 0.1 {
			t.Fatalf("TurnEvaluated = %+v ok=%v", ev, ok)
		}
		r.run(16000 + clock.MsToSamples(1600))
		commit, ok := r.first(telemetry.TurnCommitted)
		if !ok {
			t.Fatal("did not commit at wMax")
		}
		if commit.LatencyMs < 1500 || commit.LatencyMs > 1540 {
			t.Fatalf("S1 = %.1f ms, want ~1500 ms", commit.LatencyMs)
		}
	})

	t.Run("high_prob_tightens_to_wmin", func(t *testing.T) {
		cfg := experiment.Default()
		cfg.Endpoint.Arm = experiment.ArmDynamicProb
		clk := clock.NewVirtual()
		tl := telemetry.NewTimeline()
		pred := &provider.MockTurnPredictor{
			Clock:   clk,
			Latency: 30 * time.Millisecond,
			Prob:    0.95, // >= p_hi (0.8) -> w_min (200 ms)
		}
		policy := arbiter.NewDynamicProb(arbiter.DynamicProbConfig{
			FallbackSamples: clock.MsToSamples(int64(cfg.Endpoint.FixedSilenceMs)),
			WMinSamples:     clock.MsToSamples(int64(cfg.Endpoint.WMinMs)),
			WMaxSamples:     clock.MsToSamples(int64(cfg.Endpoint.WMaxMs)),
			PHi:             cfg.Endpoint.PHi,
			PLo:             cfg.Endpoint.PLo,
		})
		s := New(Deps{
			ID: 1, Clock: clk, Cfg: cfg, Policy: policy,
			ASR:       provider.NewNullASR(),
			Predictor: pred,
			LLM:       &provider.MockLLM{Clock: clk, FirstChunkIn: 5 * time.Millisecond, Reply: "ok"},
			TTS:       &provider.MockTTS{Clock: clk, TTFB: 10 * time.Millisecond, ReplyDurMs: 500},
			Rec:       tl,
		})
		s.Start(nil)
		r := &rig{clk: clk, tl: tl, s: s, cfg: cfg}
		r.speechStart(0)
		r.speechEnd(16000)
		r.run(16000 + clock.MsToSamples(300))
		commit, ok := r.first(telemetry.TurnCommitted)
		if !ok {
			t.Fatal("did not commit near wMin")
		}
		if commit.LatencyMs < 200 || commit.LatencyMs > 260 {
			t.Fatalf("S1 = %.1f ms, want ~200 ms (+ quantization)", commit.LatencyMs)
		}
	})
}

type manualTurnPredictor struct {
	reqs  []provider.TurnRequest
	sinks []func(provider.TurnResult)
}

func (m *manualTurnPredictor) PredictTurn(_ context.Context, req provider.TurnRequest, sink func(provider.TurnResult)) error {
	m.reqs = append(m.reqs, req)
	m.sinks = append(m.sinks, sink)
	return nil
}

func TestStalePredictionWithinSameTurnIsDropped(t *testing.T) {
	cfg := experiment.Default()
	cfg.Endpoint.Arm = experiment.ArmDynamicProb
	clk := clock.NewVirtual()
	tl := telemetry.NewTimeline()
	pred := &manualTurnPredictor{}
	policy := arbiter.NewDynamicProb(arbiter.DynamicProbConfig{
		FallbackSamples: clock.MsToSamples(int64(cfg.Endpoint.FixedSilenceMs)),
		WMinSamples:     clock.MsToSamples(int64(cfg.Endpoint.WMinMs)),
		WMaxSamples:     clock.MsToSamples(int64(cfg.Endpoint.WMaxMs)),
		PHi:             cfg.Endpoint.PHi,
		PLo:             cfg.Endpoint.PLo,
	})
	s := New(Deps{
		ID: 1, Clock: clk, Cfg: cfg, Policy: policy,
		ASR:       provider.NewNullASR(),
		Predictor: pred,
		LLM:       &provider.MockLLM{Clock: clk, FirstChunkIn: 5 * time.Millisecond, Reply: "ok"},
		TTS:       &provider.MockTTS{Clock: clk, TTFB: 10 * time.Millisecond, ReplyDurMs: 500},
		Rec:       tl,
	})
	s.Start(nil)
	r := &rig{clk: clk, tl: tl, s: s, cfg: cfg}

	// Pause #1 triggers prediction #1 on turn 1.
	r.speechStart(0)
	r.speechEnd(8000)
	r.run(8000 + clock.MsToSamples(160))
	if len(pred.sinks) != 1 {
		t.Fatalf("dispatched = %d, want 1", len(pred.sinks))
	}

	// User resumes speaking and pauses again on the SAME turn 1.
	r.speechStart(r.now)
	pause2End := r.now + clock.MsToSamples(400)
	r.speechEnd(pause2End)
	r.run(pause2End + clock.MsToSamples(160))
	if len(pred.sinks) != 2 {
		t.Fatalf("dispatched = %d, want 2", len(pred.sinks))
	}

	// Pause #2 gets low prob (extend to 1500 ms), then stale pause #1 arrives with high prob.
	pred.sinks[1](provider.TurnResult{EOUProb: 0.1, ModelVersion: "v1"})
	pred.sinks[0](provider.TurnResult{EOUProb: 0.95, ModelVersion: "v1"})

	r.run(pause2End + clock.MsToSamples(600))
	if _, ok := r.first(telemetry.TurnCommitted); ok {
		t.Fatal("stale prediction from pause #1 shortened pause #2 window")
	}
	if got := telemetry.Count(r.tl.Events(), telemetry.StaleDropped); got != 1 {
		t.Fatalf("StaleDropped = %d, want 1", got)
	}
}

func TestTurnPredictionLogsTurnEvaluatedAndDegraded(t *testing.T) {
	cfg := experiment.Default()
	cfg.Endpoint.Arm = experiment.ArmDynamicProb
	clk := clock.NewVirtual()
	tl := telemetry.NewTimeline()
	pred := &manualTurnPredictor{}
	var logBuf bytes.Buffer
	logger := slog.New(slog.NewTextHandler(&logBuf, &slog.HandlerOptions{Level: slog.LevelInfo}))
	policy := arbiter.NewDynamicProb(arbiter.DynamicProbConfig{
		FallbackSamples: clock.MsToSamples(int64(cfg.Endpoint.FixedSilenceMs)),
		WMinSamples:     clock.MsToSamples(int64(cfg.Endpoint.WMinMs)),
		WMaxSamples:     clock.MsToSamples(int64(cfg.Endpoint.WMaxMs)),
		PHi:             cfg.Endpoint.PHi,
		PLo:             cfg.Endpoint.PLo,
	})
	s := New(Deps{
		ID: 1, Clock: clk, Cfg: cfg, Policy: policy,
		ASR:       provider.NewNullASR(),
		Predictor: pred,
		LLM:       &provider.MockLLM{Clock: clk, FirstChunkIn: 5 * time.Millisecond, Reply: "ok"},
		TTS:       &provider.MockTTS{Clock: clk, TTFB: 10 * time.Millisecond, ReplyDurMs: 500},
		Rec:       tl,
		Log:       logger,
	})
	s.Start(nil)
	r := &rig{clk: clk, tl: tl, s: s, cfg: cfg}

	// Pause #1 -> successful prediction logs turn_evaluated.
	r.speechStart(0)
	r.speechEnd(8000)
	r.run(8000 + clock.MsToSamples(160))
	if len(pred.sinks) != 1 {
		t.Fatalf("dispatched = %d, want 1", len(pred.sinks))
	}
	pred.sinks[0](provider.TurnResult{
		EOUProb:      0.8765,
		AudioProb:    0.8,
		TextProb:     0.9,
		ModelVersion: "heuristic-v1",
		InferMs:      12,
		QueueMs:      1,
	})

	// Resume and pause #2 -> error logs inference_degraded.
	r.speechStart(r.now)
	pause2End := r.now + clock.MsToSamples(400)
	r.speechEnd(pause2End)
	r.run(pause2End + clock.MsToSamples(160))
	if len(pred.sinks) != 2 {
		t.Fatalf("dispatched = %d, want 2", len(pred.sinks))
	}
	pred.sinks[1](provider.TurnResult{Err: errors.New("deadline exceeded")})

	out := logBuf.String()
	for _, want := range []string{
		"msg=turn_evaluated",
		"eou_prob=0.8765",
		"infer_ms=12",
		"model_version=heuristic-v1",
		"level=WARN msg=inference_degraded",
		"component=turn_predictor",
	} {
		if !strings.Contains(out, want) {
			t.Fatalf("log missing %q:\n%s", want, out)
		}
	}
}

func TestTurnPredictorReevaluatesOnASRFinal(t *testing.T) {
	clk := clock.NewVirtual()
	tl := telemetry.NewTimeline()
	cfg := experiment.Default()
	cfg.Endpoint.Arm = experiment.ArmDynamicProb
	cfg.Endpoint.TTriggerMs = 128
	cfg.Endpoint.WMinMs = 200
	cfg.Endpoint.WMaxMs = 1200
	cfg.Endpoint.FixedSilenceMs = 750

	pred := &manualTurnPredictor{}
	policy := arbiter.NewDynamicProb(arbiter.DynamicProbConfig{
		FallbackSamples: clock.MsToSamples(int64(cfg.Endpoint.FixedSilenceMs)),
		WMinSamples:     clock.MsToSamples(int64(cfg.Endpoint.WMinMs)),
		WMaxSamples:     clock.MsToSamples(int64(cfg.Endpoint.WMaxMs)),
		PHi:             cfg.Endpoint.PHi,
		PLo:             cfg.Endpoint.PLo,
	})
	s := New(Deps{
		ID: 1, Clock: clk, Cfg: cfg, Policy: policy,
		ASR:       provider.NewNullASR(),
		Predictor: pred,
		LLM:       &provider.MockLLM{Clock: clk, FirstChunkIn: 5 * time.Millisecond, Reply: "ok"},
		TTS:       &provider.MockTTS{Clock: clk, TTFB: 10 * time.Millisecond, ReplyDurMs: 500},
		Rec:       tl,
	})
	s.Start(nil)
	r := &rig{clk: clk, tl: tl, s: s, cfg: cfg}

	// User finishes speaking with only partial text available at t_trigger.
	r.speechStart(0)
	s.OnASR(provider.ASRResult{Text: "Let's talk some", Final: false})
	r.speechEnd(8000)
	r.run(8000 + clock.MsToSamples(160))
	if len(pred.reqs) != 1 || pred.reqs[0].UserText != "Let's talk some" {
		t.Fatalf("initial predict reqs = %+v, want 1 req with partial text", pred.reqs)
	}
	// Initial prediction on truncated text returns very low EOU prob -> W_max = 1200 ms.
	pred.sinks[0](provider.TurnResult{EOUProb: 0.11, AudioProb: 0.30, TextProb: 0.005})

	// 160 ms later, streaming ASR Final delivers the completed sentence.
	r.run(8000 + clock.MsToSamples(320))
	s.OnASR(provider.ASRResult{Text: "Let's talk something about diving.", Final: true})
	if len(pred.reqs) != 2 || pred.reqs[1].UserText != "Let's talk something about diving." {
		t.Fatalf("re-eval predict reqs = %+v, want 2nd req with final text", pred.reqs)
	}
	if !pred.reqs[1].HasCachedAudioProb || pred.reqs[1].CachedAudioProb != 0.30 || len(pred.reqs[1].PCM16) != 0 {
		t.Fatalf("re-eval req = %+v, want HasCachedAudioProb=true CachedAudioProb=0.30 PCM16=nil", pred.reqs[1])
	}
	// A non-final partial update during EvaluatingEOU must not re-trigger prediction.
	s.OnASR(provider.ASRResult{Text: "Let's talk something about diving.", Final: false})
	if len(pred.reqs) != 2 {
		t.Fatalf("partial update triggered extra prediction: count=%d", len(pred.reqs))
	}

	// Re-evaluated EOU returns high probability -> commits well before W_max (1200 ms).
	pred.sinks[1](provider.TurnResult{EOUProb: 0.92, AudioProb: 0.30, TextProb: 0.98})
	r.run(8000 + clock.MsToSamples(400))
	if _, ok := r.first(telemetry.TurnCommitted); !ok {
		t.Fatal("expected TurnCommitted well before W_max after ASR final re-evaluation")
	}
}

func TestTurnPredictorDefersTextReevalWhileInFlight(t *testing.T) {
	clk := clock.NewVirtual()
	tl := telemetry.NewTimeline()
	cfg := experiment.Default()
	cfg.Endpoint.Arm = experiment.ArmDynamicProb
	cfg.Endpoint.TTriggerMs = 128
	cfg.Endpoint.WMinMs = 200
	cfg.Endpoint.WMaxMs = 1200
	cfg.Endpoint.FixedSilenceMs = 750

	pred := &manualTurnPredictor{}
	policy := arbiter.NewDynamicProb(arbiter.DynamicProbConfig{
		FallbackSamples: clock.MsToSamples(int64(cfg.Endpoint.FixedSilenceMs)),
		WMinSamples:     clock.MsToSamples(int64(cfg.Endpoint.WMinMs)),
		WMaxSamples:     clock.MsToSamples(int64(cfg.Endpoint.WMaxMs)),
		PHi:             cfg.Endpoint.PHi,
		PLo:             cfg.Endpoint.PLo,
	})
	s := New(Deps{
		ID: 1, Clock: clk, Cfg: cfg, Policy: policy,
		ASR:       provider.NewNullASR(),
		Predictor: pred,
		LLM:       &provider.MockLLM{Clock: clk, FirstChunkIn: 5 * time.Millisecond, Reply: "ok"},
		TTS:       &provider.MockTTS{Clock: clk, TTFB: 10 * time.Millisecond, ReplyDurMs: 500},
		Rec:       tl,
	})
	s.Start(nil)
	r := &rig{clk: clk, tl: tl, s: s, cfg: cfg}

	// Initial PredictTurn starts with empty text and stays in flight.
	r.speechStart(0)
	r.speechEnd(8000)
	r.run(8000 + clock.MsToSamples(160))
	if len(pred.reqs) != 1 {
		t.Fatalf("dispatched = %d, want 1", len(pred.reqs))
	}

	// ASR Final arrives while PredictTurn #1 is still running: must defer, not queue a 2nd full RPC.
	s.OnASR(provider.ASRResult{Text: "Hello. Nice to meet you.", Final: true})
	if len(pred.reqs) != 1 {
		t.Fatalf("expected deferred text re-eval while in flight, got %d reqs", len(pred.reqs))
	}

	// PredictTurn #1 completes with audio_prob=0.95 -> immediately triggers text-only #2 reusing 0.95.
	pred.sinks[0](provider.TurnResult{EOUProb: 0.45, AudioProb: 0.95, TextProb: 0})
	if len(pred.reqs) != 2 {
		t.Fatalf("expected text-only re-eval after #1 finished, got %d reqs", len(pred.reqs))
	}
	if !pred.reqs[1].HasCachedAudioProb || pred.reqs[1].CachedAudioProb != 0.95 || pred.reqs[1].UserText != "Hello. Nice to meet you." {
		t.Fatalf("deferred re-eval req = %+v", pred.reqs[1])
	}

	// Text-only re-eval returns high probability -> commits immediately.
	pred.sinks[1](provider.TurnResult{EOUProb: 0.97, AudioProb: 0.95, TextProb: 0.98})
	r.run(8000 + clock.MsToSamples(256))
	if _, ok := r.first(telemetry.TurnCommitted); !ok {
		t.Fatal("expected TurnCommitted after deferred text-only re-evaluation")
	}
}

func TestTurnPredictorReevaluatesOnSameTextASRFinalAfterUnfinalizedPartial(t *testing.T) {
	clk := clock.NewVirtual()
	tl := telemetry.NewTimeline()
	cfg := experiment.Default()
	cfg.Endpoint.Arm = experiment.ArmDynamicProb
	cfg.Endpoint.TTriggerMs = 128
	cfg.Endpoint.WMinMs = 200
	cfg.Endpoint.WMaxMs = 1200
	cfg.Endpoint.FixedSilenceMs = 750

	pred := &manualTurnPredictor{}
	policy := arbiter.NewDynamicProb(arbiter.DynamicProbConfig{
		FallbackSamples: clock.MsToSamples(int64(cfg.Endpoint.FixedSilenceMs)),
		WMinSamples:     clock.MsToSamples(int64(cfg.Endpoint.WMinMs)),
		WMaxSamples:     clock.MsToSamples(int64(cfg.Endpoint.WMaxMs)),
		PHi:             cfg.Endpoint.PHi,
		PLo:             cfg.Endpoint.PLo,
	})
	s := New(Deps{
		ID: 1, Clock: clk, Cfg: cfg, Policy: policy,
		ASR:       provider.NewNullASR(),
		Predictor: pred,
		LLM:       &provider.MockLLM{Clock: clk, FirstChunkIn: 5 * time.Millisecond, Reply: "ok"},
		TTS:       &provider.MockTTS{Clock: clk, TTFB: 10 * time.Millisecond, ReplyDurMs: 500},
		Rec:       tl,
	})
	s.Start(nil)
	r := &rig{clk: clk, tl: tl, s: s, cfg: cfg}

	// Initial PredictTurn runs while ASR only holds an unfinalized partial (TextEOU skipped on worker).
	r.speechStart(0)
	s.OnASR(provider.ASRResult{Text: "Hello there.", Final: false})
	r.speechEnd(8000)
	r.run(8000 + clock.MsToSamples(160))
	if len(pred.reqs) != 1 || !pred.reqs[0].TextUnfinalized {
		t.Fatalf("initial reqs = %+v, want 1 unfinalized req", pred.reqs)
	}
	pred.sinks[0](provider.TurnResult{EOUProb: 0.45, AudioProb: 0.45, TextProb: 0.0})

	// ASR Final arrives with the EXACT same text -> must trigger a single finalized text-only re-eval.
	s.OnASR(provider.ASRResult{Text: "Hello there.", Final: true, Confidence: 0.96})
	if len(pred.reqs) != 2 {
		t.Fatalf("expected finalized text re-eval for identical text after partial, got %d reqs", len(pred.reqs))
	}
	if pred.reqs[1].TextUnfinalized || !pred.reqs[1].HasCachedAudioProb || pred.reqs[1].CachedAudioProb != 0.45 {
		t.Fatalf("finalized re-eval req = %+v, want TextUnfinalized=false HasCachedAudioProb=true CachedAudioProb=0.45", pred.reqs[1])
	}
}
