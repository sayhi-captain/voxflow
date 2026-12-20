package telemetry

import (
	"math"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
)

func TestPromRegistryRenderAndHandler(t *testing.T) {
	reg := NewPromRegistry()

	reg.ActiveCalls.Inc()
	reg.ActiveCalls.Inc()
	reg.ActiveCalls.Dec()
	reg.TurnsCommitted.Add(5)
	reg.SpeculativeHits.Add(3)
	reg.BargeIn.Inc()
	reg.ToolCalls.Add(2)

	reg.S1EndpointMs.Observe(120)
	reg.S1EndpointMs.Observe(350)
	reg.S1EndpointMs.Observe(2500) // above highest finite bucket -> +Inf only

	reg.S4LLMTTFTMs.Observe(210.5)
	reg.S5TTSTTFBMs.Observe(45)

	req := httptest.NewRequest(http.MethodGet, "/metrics", nil)
	rec := httptest.NewRecorder()
	reg.Handler().ServeHTTP(rec, req)

	if rec.Code != http.StatusOK {
		t.Fatalf("status = %d, want 200", rec.Code)
	}
	if ct := rec.Header().Get("Content-Type"); ct != PromContentType {
		t.Fatalf("Content-Type = %q, want %q", ct, PromContentType)
	}

	body := rec.Body.String()
	expectedLines := []string{
		"# TYPE voxflow_active_calls gauge",
		"voxflow_active_calls 1",
		"# TYPE voxflow_turns_committed_total counter",
		"voxflow_turns_committed_total 5",
		"# TYPE voxflow_speculative_hits_total counter",
		"voxflow_speculative_hits_total 3",
		"# TYPE voxflow_barge_in_total counter",
		"voxflow_barge_in_total 1",
		"# TYPE voxflow_tool_calls_total counter",
		"voxflow_tool_calls_total 2",
		"# TYPE voxflow_s1_endpoint_ms histogram",
		`voxflow_s1_endpoint_ms_bucket{le="100"} 0`,
		`voxflow_s1_endpoint_ms_bucket{le="150"} 1`,
		`voxflow_s1_endpoint_ms_bucket{le="400"} 2`,
		`voxflow_s1_endpoint_ms_bucket{le="+Inf"} 3`,
		"voxflow_s1_endpoint_ms_sum 2970",
		"voxflow_s1_endpoint_ms_count 3",
		"# TYPE voxflow_s4_llm_ttft_ms histogram",
		`voxflow_s4_llm_ttft_ms_bucket{le="300"} 1`,
		`voxflow_s4_llm_ttft_ms_bucket{le="+Inf"} 1`,
		"voxflow_s4_llm_ttft_ms_sum 210.5",
		"voxflow_s4_llm_ttft_ms_count 1",
		"# TYPE voxflow_s5_tts_ttfb_ms histogram",
		`voxflow_s5_tts_ttfb_ms_bucket{le="50"} 1`,
		`voxflow_s5_tts_ttfb_ms_bucket{le="+Inf"} 1`,
		"voxflow_s5_tts_ttfb_ms_sum 45",
		"voxflow_s5_tts_ttfb_ms_count 1",
	}
	for _, want := range expectedLines {
		if !strings.Contains(body, want) {
			t.Errorf("metrics output missing %q\nfull output:\n%s", want, body)
		}
	}
}

func TestPromHandlerMethods(t *testing.T) {
	reg := NewPromRegistry()

	headRec := httptest.NewRecorder()
	reg.Handler().ServeHTTP(headRec, httptest.NewRequest(http.MethodHead, "/metrics", nil))
	if headRec.Code != http.StatusOK {
		t.Fatalf("HEAD status = %d, want 200", headRec.Code)
	}
	if headRec.Body.Len() != 0 {
		t.Fatalf("HEAD body len = %d, want 0", headRec.Body.Len())
	}

	postRec := httptest.NewRecorder()
	reg.Handler().ServeHTTP(postRec, httptest.NewRequest(http.MethodPost, "/metrics", nil))
	if postRec.Code != http.StatusMethodNotAllowed {
		t.Fatalf("POST status = %d, want 405", postRec.Code)
	}
}

func TestPromHistogramEdgeCases(t *testing.T) {
	h := NewPromHistogram("test_hist", "test", []float64{100, 10, 50, 10, math.NaN(), math.Inf(1)})
	h.Observe(math.NaN())
	h.Observe(math.Inf(1))
	h.Observe(math.Inf(-1))
	h.Observe(10) // exact boundary should land in le="10"
	h.Observe(50) // exact boundary should land in le="50"
	h.Observe(200)

	bounds, cum, count, sum := h.Snapshot()
	if len(bounds) != 3 || bounds[0] != 10 || bounds[1] != 50 || bounds[2] != 100 {
		t.Fatalf("bounds = %v, want [10 50 100]", bounds)
	}
	if count != 3 || sum != 260 {
		t.Fatalf("count=%d sum=%v, want count=3 sum=260", count, sum)
	}
	if cum[0] != 1 || cum[1] != 2 || cum[2] != 2 {
		t.Fatalf("cumulative buckets = %v, want [1 2 2]", cum)
	}
}

func TestPromRegistryConcurrency(t *testing.T) {
	reg := NewPromRegistry()
	const workers = 16
	const iters = 200

	var wg sync.WaitGroup
	for i := 0; i < workers; i++ {
		wg.Add(1)
		go func(id int) {
			defer wg.Done()
			for j := 0; j < iters; j++ {
				reg.ActiveCalls.Inc()
				reg.TurnsCommitted.Inc()
				reg.SpeculativeHits.Inc()
				reg.BargeIn.Inc()
				reg.ToolCalls.Inc()
				reg.S1EndpointMs.Observe(float64((j % 10) * 100))
				reg.S4LLMTTFTMs.Observe(float64((j % 8) * 150))
				reg.S5TTSTTFBMs.Observe(float64((j % 6) * 50))
				if j%20 == 0 {
					_ = reg.Render()
				}
				reg.ActiveCalls.Dec()
			}
		}(i)
	}
	wg.Wait()

	want := uint64(workers * iters)
	if got := reg.ActiveCalls.Value(); got != 0 {
		t.Fatalf("ActiveCalls = %d, want 0", got)
	}
	if got := reg.TurnsCommitted.Value(); got != want {
		t.Fatalf("TurnsCommitted = %d, want %d", got, want)
	}
	_, _, s1Count, _ := reg.S1EndpointMs.Snapshot()
	if s1Count != want {
		t.Fatalf("S1EndpointMs count = %d, want %d", s1Count, want)
	}
}

func TestPromRegistryObserveEvent(t *testing.T) {
	var nilReg *PromRegistry
	nilReg.ObserveEvent(Event{Type: TurnCommitted, LatencyMs: 120}) // must not panic

	reg := NewPromRegistry()
	reg.ObserveEvent(Event{
		Type:      TurnCommitted,
		LatencyMs: 240,
		Payload:   map[string]any{"speculative_hit": true},
	})
	reg.ObserveEvent(Event{Type: TurnCommitted, LatencyMs: 180})
	reg.ObserveEvent(Event{Type: SpeculationPromoted})
	reg.ObserveEvent(Event{Type: UserInterrupted})
	reg.ObserveEvent(Event{Type: ToolCallStarted})
	reg.ObserveEvent(Event{Type: ToolCallStarted})
	reg.ObserveEvent(Event{Type: LLMFirstToken, LatencyMs: 310})
	reg.ObserveEvent(Event{
		Type:      TTSFirstAudio,
		LatencyMs: 950, // e2e_ms; histogram should prefer s5_tts_ttfb_ms
		Payload:   map[string]any{"s5_tts_ttfb_ms": 115.5},
	})
	reg.ObserveEvent(Event{
		Type:      TTSFirstAudio,
		LatencyMs: 80, // fallback when payload lacks s5_tts_ttfb_ms
	})

	if got := reg.TurnsCommitted.Value(); got != 2 {
		t.Fatalf("TurnsCommitted = %d, want 2", got)
	}
	if got := reg.SpeculativeHits.Value(); got != 2 {
		t.Fatalf("SpeculativeHits = %d, want 2", got)
	}
	if got := reg.BargeIn.Value(); got != 1 {
		t.Fatalf("BargeIn = %d, want 1", got)
	}
	if got := reg.ToolCalls.Value(); got != 2 {
		t.Fatalf("ToolCalls = %d, want 2", got)
	}
	if _, _, c, s := reg.S1EndpointMs.Snapshot(); c != 2 || s != 420 {
		t.Fatalf("S1EndpointMs = (count=%d, sum=%v), want (2, 420)", c, s)
	}
	if _, _, c, s := reg.S4LLMTTFTMs.Snapshot(); c != 1 || s != 310 {
		t.Fatalf("S4LLMTTFTMs = (count=%d, sum=%v), want (1, 310)", c, s)
	}
	if _, _, c, s := reg.S5TTSTTFBMs.Snapshot(); c != 2 || s != 195.5 {
		t.Fatalf("S5TTSTTFBMs = (count=%d, sum=%v), want (2, 195.5)", c, s)
	}
}
