package bench

import (
	"context"
	"encoding/json"
	"math"
	"os"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/sayhi-captain/voxflow/internal/audio"
	"github.com/sayhi-captain/voxflow/internal/inference"
	"github.com/sayhi-captain/voxflow/internal/provider"
	"github.com/sayhi-captain/voxflow/internal/telemetry"
)

type workerLoadResult struct {
	Addr          string  `json:"addr"`
	Calls         int     `json:"calls"`
	Seconds       float64 `json:"seconds"`
	IntervalMs    int     `json:"interval_ms"`
	EOURequests   int64   `json:"eou_requests"`
	EOUErrors     int64   `json:"eou_errors"`
	BCRequests    int64   `json:"bc_requests"`
	BCErrors      int64   `json:"bc_errors"`
	TotalQPS      float64 `json:"total_qps"`
	EOULatencyP50 float64 `json:"eou_latency_p50_ms"`
	EOULatencyP95 float64 `json:"eou_latency_p95_ms"`
	EOULatencyP99 float64 `json:"eou_latency_p99_ms"`
	BCLatencyP50  float64 `json:"bc_latency_p50_ms"`
	BCLatencyP95  float64 `json:"bc_latency_p95_ms"`
	BCLatencyP99  float64 `json:"bc_latency_p99_ms"`
}

// TestWorkerLoad drives a live inference-worker over UDS or TCP with simulated
// concurrent voice calls (periodic PredictTurn + ClassifyBackchannel traffic)
// so Phase 6 concurrency and latency exit gates can be measured directly.
//
// Set VOXFLOW_WORKER_LOAD_ADDR (e.g. /run/voice/infer.sock or 127.0.0.1:9091)
// to enable. Skips cleanly when unset so default CI stays fast and model-free.
func TestWorkerLoad(t *testing.T) {
	addr := os.Getenv("VOXFLOW_WORKER_LOAD_ADDR")
	if addr == "" {
		t.Skip("set VOXFLOW_WORKER_LOAD_ADDR to run live inference-worker load test")
	}
	calls := envInt("VOXFLOW_WORKER_LOAD_CALLS", 30)
	seconds := envInt("VOXFLOW_WORKER_LOAD_SECONDS", 10)
	intervalMs := envInt("VOXFLOW_WORKER_LOAD_INTERVAL_MS", 2000)
	timeoutMs := envInt("VOXFLOW_WORKER_LOAD_TIMEOUT_MS", 500)

	cli, err := inference.NewClient(inference.Config{
		Address: addr,
		Timeout: time.Duration(timeoutMs) * time.Millisecond,
	})
	if err != nil {
		t.Fatalf("NewClient(%q): %v", addr, err)
	}
	if _, err := cli.Health(context.Background()); err != nil {
		t.Fatalf("worker health check failed: %v", err)
	}

	// Build a realistic 2-second 16 kHz PCM16 speech-like buffer.
	pcm := make([]int16, 2*audio.SampleRate)
	for i := range pcm {
		pcm[i] = int16(0.15 * 32767.0 * math.Sin(2*math.Pi*220*float64(i)/audio.SampleRate))
	}
	eouSamples := []struct {
		agent string
		user  string
		lang  string
	}{
		{"How can I help you today?", "I would like to check my order status please", "en-US"},
		{"Can you share your booking code?", "Sure, my code is four two", "en-US"},
		{"请问有什么可以帮您？", "我想把明天的预约改到下午三点", "zh-CN"},
		{"好的，请确认一下手机号。", "我的手机号是幺三八", "zh-CN"},
	}
	bcSamples := []struct {
		text     string
		speechMs uint32
		lang     string
	}{
		{"uh-huh", 240, "en-US"},
		{"stop", 320, "en-US"},
		{"好的", 260, "zh-CN"},
		{"等一下", 360, "zh-CN"},
	}

	ctx, cancel := context.WithTimeout(context.Background(), time.Duration(seconds)*time.Second)
	defer cancel()

	var (
		eouReqs atomic.Int64
		eouErrs atomic.Int64
		bcReqs  atomic.Int64
		bcErrs  atomic.Int64
		mu      sync.Mutex
		wg      sync.WaitGroup
	)
	eouHist := telemetry.NewHistogram(0.1, 10000)
	bcHist := telemetry.NewHistogram(0.1, 10000)

	interval := time.Duration(intervalMs) * time.Millisecond
	begin := time.Now()
	for i := 0; i < calls; i++ {
		wg.Add(1)
		go func(callIdx int) {
			defer wg.Done()
			// Stagger initial phase across simulated calls to avoid lockstep bursts.
			stagger := time.Duration(callIdx) * interval / time.Duration(calls)
			select {
			case <-ctx.Done():
				return
			case <-time.After(stagger):
			}
			ticker := time.NewTicker(interval)
			defer ticker.Stop()
			step := callIdx
			for {
				s := eouSamples[step%len(eouSamples)]
				t0 := time.Now()
				err := cli.PredictTurn(ctx, provider.TurnRequest{
					PCM16:         pcm,
					AgentText:     s.agent,
					UserText:      s.user,
					Language:      s.lang,
					ASRConfidence: 0.95,
				}, func(provider.TurnResult) {})
				durMs := float64(time.Since(t0)) / float64(time.Millisecond)
				if ctx.Err() != nil {
					return
				}
				eouReqs.Add(1)
				if err != nil {
					eouErrs.Add(1)
				} else {
					mu.Lock()
					eouHist.Observe(durMs)
					mu.Unlock()
				}

				// Roughly 1 backchannel check for every 3 turn evaluations.
				if step%3 == 0 {
					bc := bcSamples[step%len(bcSamples)]
					tb := time.Now()
					bcErr := cli.ClassifyBackchannel(ctx, provider.BackchannelRequest{
						Text:     bc.text,
						SpeechMs: bc.speechMs,
						Language: bc.lang,
					}, func(provider.BackchannelResult) {})
					bcDurMs := float64(time.Since(tb)) / float64(time.Millisecond)
					if ctx.Err() != nil {
						return
					}
					bcReqs.Add(1)
					if bcErr != nil {
						bcErrs.Add(1)
					} else {
						mu.Lock()
						bcHist.Observe(bcDurMs)
						mu.Unlock()
					}
				}
				step++
				select {
				case <-ctx.Done():
					return
				case <-ticker.C:
				}
			}
		}(i)
	}
	wg.Wait()
	elapsed := time.Since(begin).Seconds()

	total := eouReqs.Load() + bcReqs.Load()
	res := workerLoadResult{
		Addr:          addr,
		Calls:         calls,
		Seconds:       elapsed,
		IntervalMs:    intervalMs,
		EOURequests:   eouReqs.Load(),
		EOUErrors:     eouErrs.Load(),
		BCRequests:    bcReqs.Load(),
		BCErrors:      bcErrs.Load(),
		TotalQPS:      float64(total) / math.Max(elapsed, 0.001),
		EOULatencyP50: eouHist.Quantile(0.50),
		EOULatencyP95: eouHist.Quantile(0.95),
		EOULatencyP99: eouHist.Quantile(0.99),
		BCLatencyP50:  bcHist.Quantile(0.50),
		BCLatencyP95:  bcHist.Quantile(0.95),
		BCLatencyP99:  bcHist.Quantile(0.99),
	}
	b, _ := json.MarshalIndent(res, "", "  ")
	t.Logf("Worker load (%d calls, %.1fs):\n%s", calls, elapsed, b)
	if out := os.Getenv("VOXFLOW_WORKER_LOAD_OUT"); out != "" {
		_ = os.MkdirAll(dirOf(out), 0o755)
		if err := os.WriteFile(out, append(b, '\n'), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	if res.EOURequests == 0 {
		t.Fatalf("no EOU requests completed")
	}
	if errRate := float64(res.EOUErrors+res.BCErrors) / float64(total); errRate > 0.05 {
		t.Errorf("worker load error rate = %.2f%% (%d/%d), want <= 5%%", errRate*100, res.EOUErrors+res.BCErrors, total)
	}
}
