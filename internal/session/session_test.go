package session

import (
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
