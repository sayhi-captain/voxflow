// Package bench holds the concurrency smoke test (design 9, Phase 0: "a small
// mock-provider concurrency run (Tier-A smoke) to de-risk the kernel early").
//
// It is a smoke test, not the Tier-A gate: CI runners are small and shared, so
// the assertion is deliberately loose. The numbers it reports (tick lateness,
// pacer lateness, GC pause) are what replace the section 5.3 estimates once
// run on the target 16 vCPU machine.
package bench

import (
	"context"
	"encoding/json"
	"math"
	"math/rand"
	"os"
	"runtime"
	"runtime/debug"
	"strconv"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/sayhi-captain/voxflow/internal/arbiter"
	"github.com/sayhi-captain/voxflow/internal/audio"
	"github.com/sayhi-captain/voxflow/internal/clock"
	"github.com/sayhi-captain/voxflow/internal/experiment"
	"github.com/sayhi-captain/voxflow/internal/pacer"
	"github.com/sayhi-captain/voxflow/internal/provider"
	"github.com/sayhi-captain/voxflow/internal/session"
	"github.com/sayhi-captain/voxflow/internal/telemetry"
	"github.com/sayhi-captain/voxflow/internal/vad"
)

func envInt(name string, def int) int {
	if v, err := strconv.Atoi(os.Getenv(name)); err == nil && v > 0 {
		return v
	}
	return def
}

// countingRecorder keeps the hot path free of timeline growth.
type countingRecorder struct {
	byType sync.Map // EventType -> *atomic.Int64
}

func (c *countingRecorder) Emit(e telemetry.Event) {
	v, _ := c.byType.LoadOrStore(e.Type, new(atomic.Int64))
	v.(*atomic.Int64).Add(1)
}

func (c *countingRecorder) get(t telemetry.EventType) int64 {
	if v, ok := c.byType.Load(t); ok {
		return v.(*atomic.Int64).Load()
	}
	return 0
}

type smokeResult struct {
	Sessions         int     `json:"sessions"`
	Shards           int     `json:"shards"`
	Seconds          float64 `json:"seconds"`
	NumCPU           int     `json:"num_cpu"`
	TickLatenessP50  float64 `json:"vad_tick_lateness_p50_ms"`
	TickLatenessP99  float64 `json:"vad_tick_lateness_p99_ms"`
	TickLatenessMax  float64 `json:"vad_tick_lateness_max_ms"`
	TickWorkP99Ms    float64 `json:"vad_tick_work_p99_ms"`
	PacerLatenessP50 float64 `json:"pacer_lateness_p50_ms"`
	PacerLatenessP99 float64 `json:"pacer_lateness_p99_ms"`
	PacerFrames      uint64  `json:"pacer_frames"`
	PacerFramesWant  uint64  `json:"pacer_frames_expected"`
	GCCount          int64   `json:"gc_count"`
	GCPauseP99Ms     float64 `json:"gc_pause_p99_ms"`
	GCPauseMaxMs     float64 `json:"gc_pause_max_ms"`
	Commits          int64   `json:"turn_commits"`
	FirstAudio       int64   `json:"first_audio"`
	StaleDropped     int64   `json:"stale_dropped"`
}

func TestTierASmoke(t *testing.T) {
	if testing.Short() {
		t.Skip("realtime smoke test")
	}
	sessions := envInt("VOXFLOW_SMOKE_SESSIONS", 50)
	seconds := envInt("VOXFLOW_SMOKE_SECONDS", 3)
	shards := runtime.NumCPU() / 4
	if shards < 1 {
		shards = 1
	}

	cfg := experiment.Default()
	cfg.Clock = experiment.ClockRealtime
	clk := clock.NewReal()
	rec := &countingRecorder{}
	pc := pacer.New()

	// Per-session audio: loop of 1.0 s speech + 0.9 s silence at a per-session
	// phase offset, so commits/replies happen continuously across sessions.
	const loopMs = 1900
	loop := make([]int16, loopMs*16)
	rng := rand.New(rand.NewSource(1))
	for i := range loop {
		v := 0.0005 * rng.NormFloat64()
		if i < 1000*16 {
			v += 0.1 * math.Sin(2*math.Pi*180*float64(i)/audio.SampleRate)
		}
		loop[i] = int16(v * 32767)
	}

	type sess struct {
		id    uint32
		s     *session.Session
		phase int // sample offset into loop
	}
	all := make([]*sess, sessions)
	p := cfg.Providers
	for i := range all {
		id := uint32(i + 1)
		s := session.New(session.Deps{
			ID: id, Clock: clk, Cfg: cfg,
			Policy: arbiter.NewFixed(clock.MsToSamples(int64(cfg.Endpoint.FixedSilenceMs))),
			LLM:    &provider.MockLLM{Clock: clk, FirstChunkIn: time.Duration(p.MockLLMFirstChunkMs) * time.Millisecond, Reply: "x"},
			TTS:    &provider.MockTTS{Clock: clk, TTFB: time.Duration(p.MockTTSFirstAudioMs) * time.Millisecond, ReplyDurMs: 800},
			Rec:    rec,
		})
		s.Start(nil)
		all[i] = &sess{id: id, s: s, phase: (i * 7919) % len(loop)}
		pc.Add(id, 0, func(pacer.Due) {}) // outbound 20 ms stream, sink does no work
	}

	ctx, cancel := context.WithTimeout(context.Background(), time.Duration(seconds)*time.Second)
	defer cancel()

	var wg sync.WaitGroup
	wg.Add(1)
	go func() { defer wg.Done(); pc.Run(ctx, clk) }()

	// One goroutine per shard, each owning an engine and a slice of sessions.
	tickLate := telemetry.NewHistogram(0.05, 2000)
	tickWork := telemetry.NewHistogram(0.01, 2000)
	const tick = 32 * time.Millisecond
	startGC := new(debug.GCStats)
	debug.ReadGCStats(startGC)
	begin := time.Now()

	for sh := 0; sh < shards; sh++ {
		var mine []*sess
		for i := sh; i < len(all); i += shards {
			mine = append(mine, all[i])
		}
		wg.Add(1)
		go func() {
			defer wg.Done()
			eng := vad.NewEngine(vad.NewEnergyModel(cfg.VAD.EnergyCenterDB, cfg.VAD.EnergySlopeDB), vad.DefaultConfig())
			batch := make([]vad.Block, len(mine))
			bufs := make([][]int16, len(mine))
			for i := range bufs {
				bufs[i] = make([]int16, audio.VADBlock)
			}
			next := time.Now().Add(tick)
			var pts int64
			for ctx.Err() == nil {
				if d := time.Until(next); d > 0 {
					time.Sleep(d)
				}
				late := time.Since(next)
				tickLate.Observe(float64(late) / float64(time.Millisecond))
				w0 := time.Now()
				for i, ss := range mine {
					off := (ss.phase + int(pts)) % len(loop)
					for j := range bufs[i] {
						bufs[i][j] = loop[(off+j)%len(loop)]
					}
					batch[i] = vad.Block{Session: ss.id, PtsSamples: pts, Samples: bufs[i]}
				}
				res := eng.ProcessTick(batch)
				for i, ss := range mine {
					ss.s.OnVAD(res[i])
					ss.s.Tick() //nolint:contextcheck // session manages per-generation contexts internally
				}
				tickWork.Observe(float64(time.Since(w0)) / float64(time.Millisecond))
				pts += audio.VADBlock
				next = next.Add(tick)
			}
		}()
	}
	wg.Wait()
	elapsed := time.Since(begin)

	var stale int64
	for _, ss := range all {
		st := ss.s.Stats()
		stale += int64(st.StaleAgent + st.StaleUser)
		ss.s.Close()
	}

	gc := new(debug.GCStats)
	gc.PauseQuantiles = make([]time.Duration, 101)
	debug.ReadGCStats(gc)
	res := smokeResult{
		Sessions: sessions, Shards: shards, Seconds: elapsed.Seconds(), NumCPU: runtime.NumCPU(),
		TickLatenessP50: tickLate.Quantile(0.50), TickLatenessP99: tickLate.Quantile(0.99), TickLatenessMax: tickLate.Max(),
		TickWorkP99Ms:    tickWork.Quantile(0.99),
		PacerLatenessP50: pc.LatenessMs.Quantile(0.50), PacerLatenessP99: pc.LatenessMs.Quantile(0.99),
		PacerFrames:     pc.Frames(),
		PacerFramesWant: uint64(float64(sessions) * elapsed.Seconds() * 50),
		Commits:         rec.get(telemetry.TurnCommitted),
		FirstAudio:      rec.get(telemetry.TTSFirstAudio),
		StaleDropped:    stale,
	}
	res.GCCount = gc.NumGC - startGC.NumGC
	if len(gc.PauseQuantiles) == 101 && gc.NumGC > 0 {
		res.GCPauseP99Ms = float64(gc.PauseQuantiles[99]) / float64(time.Millisecond)
		res.GCPauseMaxMs = float64(gc.PauseQuantiles[100]) / float64(time.Millisecond)
	}
	b, _ := json.MarshalIndent(res, "", "  ")
	t.Logf("Tier-A smoke (%d sessions, %d shards, %d CPU):\n%s", sessions, shards, runtime.NumCPU(), b)
	if out := os.Getenv("VOXFLOW_SMOKE_OUT"); out != "" {
		_ = os.MkdirAll(dirOf(out), 0o755)
		if err := os.WriteFile(out, append(b, '\n'), 0o644); err != nil {
			t.Fatal(err)
		}
	}

	// Loose sanity assertions (the real gate is tick P99 < 5 ms on 16 vCPU).
	if res.Commits == 0 || res.FirstAudio == 0 {
		t.Fatalf("no commits/replies happened: %+v", res)
	}
	if limit := 25.0; res.TickLatenessP99 > limit {
		t.Errorf("VAD tick lateness P99 = %.2f ms, want <= %.0f ms even on a shared CI runner", res.TickLatenessP99, limit)
	}
	if got, want := float64(res.PacerFrames), float64(res.PacerFramesWant); got < 0.95*want {
		t.Errorf("pacer emitted %v frames, want >= 95%% of %v (audio gaps)", got, want)
	}
}

func dirOf(p string) string {
	for i := len(p) - 1; i >= 0; i-- {
		if p[i] == '/' {
			return p[:i]
		}
	}
	return "."
}
