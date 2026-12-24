package bench

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"net/http"
	"os"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/sayhi-captain/voxflow/internal/audio"
	"github.com/sayhi-captain/voxflow/internal/inference"
	"github.com/sayhi-captain/voxflow/internal/provider"
	"github.com/sayhi-captain/voxflow/internal/telemetry"
)

type workerLoadConfig struct {
	Addr         string
	Calls        int
	Seconds      int
	IntervalMs   int
	TimeoutMs    int
	MaxErrorRate float64
	MaxEOUP95Ms  float64
	MaxBCP95Ms   float64
}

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

func runWorkerLoad(ctx context.Context, cli *inference.Client, cfg workerLoadConfig) workerLoadResult {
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
		{"等等", 360, "zh-CN"},
	}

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

	interval := time.Duration(cfg.IntervalMs) * time.Millisecond
	begin := time.Now()
	for i := 0; i < cfg.Calls; i++ {
		wg.Add(1)
		go func(callIdx int) {
			defer wg.Done()
			// Stagger initial phase across simulated calls to avoid lockstep bursts.
			stagger := time.Duration(callIdx) * interval / time.Duration(cfg.Calls)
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
				eouRes := cli.PredictTurnSync(ctx, provider.TurnRequest{
					PCM16:         pcm,
					AgentText:     s.agent,
					UserText:      s.user,
					Language:      s.lang,
					ASRConfidence: 0.95,
				})
				durMs := float64(time.Since(t0)) / float64(time.Millisecond)
				if ctx.Err() != nil {
					return
				}
				eouReqs.Add(1)
				if eouRes.Err != nil {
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
					bcRes := cli.ClassifyBackchannelSync(ctx, provider.BackchannelRequest{
						Text:     bc.text,
						SpeechMs: bc.speechMs,
						Language: bc.lang,
					})
					bcDurMs := float64(time.Since(tb)) / float64(time.Millisecond)
					if ctx.Err() != nil {
						return
					}
					bcReqs.Add(1)
					if bcRes.Err != nil {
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
	return workerLoadResult{
		Addr:          cfg.Addr,
		Calls:         cfg.Calls,
		Seconds:       elapsed,
		IntervalMs:    cfg.IntervalMs,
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
}

func validateWorkerLoad(res workerLoadResult, cfg workerLoadConfig) error {
	total := res.EOURequests + res.BCRequests
	if res.EOURequests == 0 || total == 0 {
		return fmt.Errorf("no EOU requests completed")
	}
	totalErrs := res.EOUErrors + res.BCErrors
	errRate := float64(totalErrs) / float64(total)
	if errRate > cfg.MaxErrorRate {
		return fmt.Errorf("worker load error rate = %.2f%% (%d/%d), want <= %.2f%%",
			errRate*100, totalErrs, total, cfg.MaxErrorRate*100)
	}
	if cfg.MaxEOUP95Ms > 0 && res.EOURequests > res.EOUErrors && res.EOULatencyP95 > cfg.MaxEOUP95Ms {
		return fmt.Errorf("EOU latency P95 = %.1f ms, want <= %.1f ms", res.EOULatencyP95, cfg.MaxEOUP95Ms)
	}
	if cfg.MaxBCP95Ms > 0 && res.BCRequests > res.BCErrors && res.BCLatencyP95 > cfg.MaxBCP95Ms {
		return fmt.Errorf("backchannel latency P95 = %.1f ms, want <= %.1f ms", res.BCLatencyP95, cfg.MaxBCP95Ms)
	}
	return nil
}

// TestWorkerLoad drives a live inference-worker over UDS or TCP with simulated
// concurrent voice calls (periodic synchronous PredictTurnSync +
// ClassifyBackchannelSync traffic) so Phase 6 concurrency and latency exit
// gates can be measured directly.
//
// Set VOXFLOW_WORKER_LOAD_ADDR (e.g. /run/voice/infer.sock or 127.0.0.1:9091)
// to enable. Skips cleanly when unset so default CI stays fast and model-free.
func TestWorkerLoad(t *testing.T) {
	addr := os.Getenv("VOXFLOW_WORKER_LOAD_ADDR")
	if addr == "" {
		t.Skip("set VOXFLOW_WORKER_LOAD_ADDR to run live inference-worker load test")
	}
	cfg := workerLoadConfig{
		Addr:         addr,
		Calls:        envInt("VOXFLOW_WORKER_LOAD_CALLS", 30),
		Seconds:      envInt("VOXFLOW_WORKER_LOAD_SECONDS", 10),
		IntervalMs:   envInt("VOXFLOW_WORKER_LOAD_INTERVAL_MS", 2000),
		TimeoutMs:    envInt("VOXFLOW_WORKER_LOAD_TIMEOUT_MS", 500),
		MaxErrorRate: 0.05,
		MaxEOUP95Ms:  float64(envInt("VOXFLOW_WORKER_LOAD_MAX_EOU_P95_MS", 400)),
		MaxBCP95Ms:   float64(envInt("VOXFLOW_WORKER_LOAD_MAX_BC_P95_MS", 80)),
	}

	cli, err := inference.NewClient(inference.Config{
		Address: cfg.Addr,
		Timeout: time.Duration(cfg.TimeoutMs) * time.Millisecond,
	})
	if err != nil {
		t.Fatalf("NewClient(%q): %v", cfg.Addr, err)
	}
	if _, err := cli.Health(context.Background()); err != nil {
		t.Fatalf("worker health check failed: %v", err)
	}

	ctx, cancel := context.WithTimeout(context.Background(), time.Duration(cfg.Seconds)*time.Second)
	defer cancel()

	res := runWorkerLoad(ctx, cli, cfg)
	b, _ := json.MarshalIndent(res, "", "  ")
	t.Logf("Worker load (%d calls, %.1fs):\n%s", cfg.Calls, res.Seconds, b)
	if out := os.Getenv("VOXFLOW_WORKER_LOAD_OUT"); out != "" {
		_ = os.MkdirAll(dirOf(out), 0o755)
		if err := os.WriteFile(out, append(b, '\n'), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	if err := validateWorkerLoad(res, cfg); err != nil {
		t.Fatal(err)
	}
}

type roundTripFunc func(*http.Request) (*http.Response, error)

func (f roundTripFunc) RoundTrip(r *http.Request) (*http.Response, error) { return f(r) }

func newFakeWorkerClient(t *testing.T, delay time.Duration, fail bool, timeout time.Duration) *inference.Client {
	t.Helper()
	hc := &http.Client{
		Transport: roundTripFunc(func(r *http.Request) (*http.Response, error) {
			if delay > 0 {
				select {
				case <-r.Context().Done():
					return nil, r.Context().Err()
				case <-time.After(delay):
				}
			}
			status := http.StatusOK
			body := `{"eou_prob":0.8,"audio_prob":0.8,"text_prob":0.8,"model_version":"fake","infer_ms":1,"queue_ms":0,"batch_size":1}`
			if fail {
				status = http.StatusInternalServerError
				body = `{"error":"injected failure"}`
			} else if r.URL.Path == "/v1/classify_backchannel" {
				body = `{"is_backchannel":true,"confidence":0.9,"intent_label":"backchannel","model_version":"fake","infer_ms":1}`
			}
			return &http.Response{
				StatusCode: status,
				Header:     http.Header{"Content-Type": []string{"application/json"}},
				Body:       io.NopCloser(strings.NewReader(body)),
				Request:    r,
			}, nil
		}),
	}
	cli, err := inference.NewClient(inference.Config{
		Address:    "http://fake-worker.local",
		Timeout:    timeout,
		HTTPClient: hc,
	})
	if err != nil {
		t.Fatal(err)
	}
	return cli
}

func TestWorkerLoadDetectsFailureAndLatencyBreach(t *testing.T) {
	t.Run("failing_worker_rejected", func(t *testing.T) {
		cli := newFakeWorkerClient(t, 10*time.Millisecond, true, 200*time.Millisecond)
		cfg := workerLoadConfig{
			Addr: "http://fake-worker.local", Calls: 4, Seconds: 1, IntervalMs: 120, TimeoutMs: 200,
			MaxErrorRate: 0.05, MaxEOUP95Ms: 100, MaxBCP95Ms: 80,
		}
		ctx, cancel := context.WithTimeout(context.Background(), 350*time.Millisecond)
		defer cancel()
		res := runWorkerLoad(ctx, cli, cfg)
		if res.EOURequests == 0 || res.EOUErrors != res.EOURequests {
			t.Fatalf("expected all EOU requests to fail, got reqs=%d errs=%d", res.EOURequests, res.EOUErrors)
		}
		if res.BCRequests == 0 || res.BCErrors != res.BCRequests {
			t.Fatalf("expected all BC requests to fail, got reqs=%d errs=%d", res.BCRequests, res.BCErrors)
		}
		if err := validateWorkerLoad(res, cfg); err == nil {
			t.Fatalf("expected validateWorkerLoad to reject failing worker, got nil (%+v)", res)
		}
	})

	t.Run("slow_worker_rejected", func(t *testing.T) {
		cli := newFakeWorkerClient(t, 45*time.Millisecond, false, 300*time.Millisecond)
		cfg := workerLoadConfig{
			Addr: "http://fake-worker.local", Calls: 3, Seconds: 1, IntervalMs: 150, TimeoutMs: 300,
			MaxErrorRate: 0.05, MaxEOUP95Ms: 20, MaxBCP95Ms: 80,
		}
		ctx, cancel := context.WithTimeout(context.Background(), 350*time.Millisecond)
		defer cancel()
		res := runWorkerLoad(ctx, cli, cfg)
		if res.EOUErrors != 0 || res.EOULatencyP95 < 40 {
			t.Fatalf("expected >=40ms measured EOU P95 with 0 errors, got %+v", res)
		}
		if err := validateWorkerLoad(res, cfg); err == nil {
			t.Fatalf("expected validateWorkerLoad to reject slow worker, got nil (%+v)", res)
		}
	})

	t.Run("healthy_worker_passes", func(t *testing.T) {
		cli := newFakeWorkerClient(t, 2*time.Millisecond, false, 200*time.Millisecond)
		cfg := workerLoadConfig{
			Addr: "http://fake-worker.local", Calls: 3, Seconds: 1, IntervalMs: 100, TimeoutMs: 200,
			MaxErrorRate: 0.05, MaxEOUP95Ms: 100, MaxBCP95Ms: 80,
		}
		ctx, cancel := context.WithTimeout(context.Background(), 300*time.Millisecond)
		defer cancel()
		res := runWorkerLoad(ctx, cli, cfg)
		if err := validateWorkerLoad(res, cfg); err != nil {
			t.Fatalf("expected healthy worker to pass, got %v (%+v)", err, res)
		}
	})
}
