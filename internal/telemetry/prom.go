package telemetry

import (
	"fmt"
	"io"
	"math"
	"net/http"
	"sort"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
)

// PromContentType is the Prometheus text exposition format 0.0.4 media type.
const PromContentType = "text/plain; version=0.0.4; charset=utf-8"

// Default stage latency histogram bucket upper bounds (milliseconds).
var (
	DefaultS1EndpointBuckets = []float64{50, 100, 150, 200, 300, 400, 500, 750, 1000, 1500, 2000}
	DefaultS4LLMTTFTBuckets  = []float64{50, 100, 200, 300, 500, 750, 1000, 1500, 2000, 3000, 5000}
	DefaultS5TTSTTFBBuckets  = []float64{25, 50, 100, 150, 200, 300, 500, 750, 1000, 2000}
)

// PromCounter is a thread-safe, monotonically increasing Prometheus counter.
type PromCounter struct {
	name string
	help string
	val  atomic.Uint64
}

// NewPromCounter creates a new counter metric.
func NewPromCounter(name, help string) *PromCounter {
	return &PromCounter{name: name, help: help}
}

// Inc increments the counter by 1.
func (c *PromCounter) Inc() { c.val.Add(1) }

// Add increments the counter by n.
func (c *PromCounter) Add(n uint64) { c.val.Add(n) }

// Value returns the current counter value.
func (c *PromCounter) Value() uint64 { return c.val.Load() }

// PromGauge is a thread-safe Prometheus gauge that can increase or decrease.
type PromGauge struct {
	name string
	help string
	val  atomic.Int64
}

// NewPromGauge creates a new gauge metric.
func NewPromGauge(name, help string) *PromGauge {
	return &PromGauge{name: name, help: help}
}

// Inc increments the gauge by 1.
func (g *PromGauge) Inc() { g.val.Add(1) }

// Dec decrements the gauge by 1.
func (g *PromGauge) Dec() { g.val.Add(-1) }

// Add adds delta to the gauge.
func (g *PromGauge) Add(delta int64) { g.val.Add(delta) }

// Set sets the gauge to v.
func (g *PromGauge) Set(v int64) { g.val.Store(v) }

// Value returns the current gauge value.
func (g *PromGauge) Value() int64 { return g.val.Load() }

// PromHistogram is a thread-safe Prometheus histogram with configurable upper bounds.
type PromHistogram struct {
	name   string
	help   string
	bounds []float64

	mu     sync.Mutex
	counts []uint64 // non-cumulative counts per finite bucket; len == len(bounds)
	count  uint64
	sum    float64
}

// NewPromHistogram creates a histogram with sorted, deduplicated finite upper bounds.
func NewPromHistogram(name, help string, bounds []float64) *PromHistogram {
	cleaned := make([]float64, 0, len(bounds))
	for _, b := range bounds {
		if math.IsNaN(b) || math.IsInf(b, 0) {
			continue
		}
		cleaned = append(cleaned, b)
	}
	sort.Float64s(cleaned)
	uniq := cleaned[:0]
	for _, b := range cleaned {
		if len(uniq) == 0 || uniq[len(uniq)-1] != b {
			uniq = append(uniq, b)
		}
	}
	return &PromHistogram{
		name:   name,
		help:   help,
		bounds: uniq,
		counts: make([]uint64, len(uniq)),
	}
}

// Observe records a single observation v. NaN and +/-Inf values are ignored.
func (h *PromHistogram) Observe(v float64) {
	if math.IsNaN(v) || math.IsInf(v, 0) {
		return
	}
	idx := sort.SearchFloat64s(h.bounds, v)
	h.mu.Lock()
	if idx < len(h.counts) {
		h.counts[idx]++
	}
	h.count++
	h.sum += v
	h.mu.Unlock()
}

// Snapshot returns a consistent copy of cumulative bucket counts, total count, and sum.
func (h *PromHistogram) Snapshot() (bounds []float64, cumulative []uint64, count uint64, sum float64) {
	h.mu.Lock()
	defer h.mu.Unlock()
	bounds = append([]float64(nil), h.bounds...)
	cumulative = make([]uint64, len(h.counts))
	var acc uint64
	for i, c := range h.counts {
		acc += c
		cumulative[i] = acc
	}
	return bounds, cumulative, h.count, h.sum
}

// PromRegistry holds voxflow-server's standard Prometheus metrics and renders
// them in Prometheus text exposition format without third-party dependencies.
type PromRegistry struct {
	ActiveCalls     *PromGauge
	TurnsCommitted  *PromCounter
	SpeculativeHits *PromCounter
	BargeIn         *PromCounter
	ToolCalls       *PromCounter
	S1EndpointMs    *PromHistogram
	S4LLMTTFTMs     *PromHistogram
	S5TTSTTFBMs     *PromHistogram

	mu         sync.RWMutex
	counters   map[string]*PromCounter
	gauges     map[string]*PromGauge
	histograms map[string]*PromHistogram
}

// NewPromRegistry constructs a PromRegistry pre-populated with all standard
// voxflow-server metrics.
func NewPromRegistry() *PromRegistry {
	r := &PromRegistry{
		ActiveCalls: NewPromGauge(
			"voxflow_active_calls",
			"Current number of active voice call sessions.",
		),
		TurnsCommitted: NewPromCounter(
			"voxflow_turns_committed_total",
			"Total number of user turns committed to LLM generation.",
		),
		SpeculativeHits: NewPromCounter(
			"voxflow_speculative_hits_total",
			"Total number of speculative LLM pre-generations reused on commit.",
		),
		BargeIn: NewPromCounter(
			"voxflow_barge_in_total",
			"Total number of user barge-in interruptions.",
		),
		ToolCalls: NewPromCounter(
			"voxflow_tool_calls_total",
			"Total number of LLM tool calls executed.",
		),
		S1EndpointMs: NewPromHistogram(
			"voxflow_s1_endpoint_ms",
			"Stage 1 end-of-utterance endpointing latency in milliseconds.",
			DefaultS1EndpointBuckets,
		),
		S4LLMTTFTMs: NewPromHistogram(
			"voxflow_s4_llm_ttft_ms",
			"Stage 4 LLM time-to-first-token latency in milliseconds.",
			DefaultS4LLMTTFTBuckets,
		),
		S5TTSTTFBMs: NewPromHistogram(
			"voxflow_s5_tts_ttfb_ms",
			"Stage 5 TTS time-to-first-byte latency in milliseconds.",
			DefaultS5TTSTTFBBuckets,
		),
		counters:   make(map[string]*PromCounter),
		gauges:     make(map[string]*PromGauge),
		histograms: make(map[string]*PromHistogram),
	}

	r.RegisterGauge(r.ActiveCalls)
	r.RegisterCounter(r.TurnsCommitted)
	r.RegisterCounter(r.SpeculativeHits)
	r.RegisterCounter(r.BargeIn)
	r.RegisterCounter(r.ToolCalls)
	r.RegisterHistogram(r.S1EndpointMs)
	r.RegisterHistogram(r.S4LLMTTFTMs)
	r.RegisterHistogram(r.S5TTSTTFBMs)
	return r
}

// ObserveEvent updates Prometheus counters and histograms from a control-plane
// telemetry event. Nil-safe so callers can pass an optional registry directly.
func (r *PromRegistry) ObserveEvent(e Event) {
	if r == nil {
		return
	}
	switch e.Type {
	case TurnCommitted:
		r.TurnsCommitted.Inc()
		if e.LatencyMs > 0 {
			r.S1EndpointMs.Observe(e.LatencyMs)
		}
		if hit, ok := e.Payload["speculative_hit"].(bool); ok && hit {
			r.SpeculativeHits.Inc()
		}
	case SpeculationPromoted:
		r.SpeculativeHits.Inc()
	case UserInterrupted:
		r.BargeIn.Inc()
	case ToolCallStarted:
		r.ToolCalls.Inc()
	case LLMFirstToken:
		if e.LatencyMs > 0 {
			r.S4LLMTTFTMs.Observe(e.LatencyMs)
		}
	case TTSFirstAudio:
		if v, ok := payloadFloat64(e.Payload, "s5_tts_ttfb_ms"); ok && v > 0 {
			r.S5TTSTTFBMs.Observe(v)
		} else if e.LatencyMs > 0 {
			r.S5TTSTTFBMs.Observe(e.LatencyMs)
		}
	}
}

func payloadFloat64(p map[string]any, key string) (float64, bool) {
	if p == nil {
		return 0, false
	}
	switch v := p[key].(type) {
	case float64:
		return v, true
	case float32:
		return float64(v), true
	case int:
		return float64(v), true
	case int64:
		return float64(v), true
	case uint64:
		return float64(v), true
	default:
		return 0, false
	}
}

// RegisterCounter registers a custom counter metric by its name.
func (r *PromRegistry) RegisterCounter(c *PromCounter) {
	if c == nil || c.name == "" {
		return
	}
	r.mu.Lock()
	r.counters[c.name] = c
	r.mu.Unlock()
}

// RegisterGauge registers a custom gauge metric by its name.
func (r *PromRegistry) RegisterGauge(g *PromGauge) {
	if g == nil || g.name == "" {
		return
	}
	r.mu.Lock()
	r.gauges[g.name] = g
	r.mu.Unlock()
}

// RegisterHistogram registers a custom histogram metric by its name.
func (r *PromRegistry) RegisterHistogram(h *PromHistogram) {
	if h == nil || h.name == "" {
		return
	}
	r.mu.Lock()
	r.histograms[h.name] = h
	r.mu.Unlock()
}

// Render returns the full Prometheus text exposition payload.
func (r *PromRegistry) Render() string {
	var b strings.Builder
	_, _ = r.WriteTo(&b)
	return b.String()
}

// WriteTo writes all registered metrics in deterministic alphabetical order
// using Prometheus text exposition format 0.0.4.
func (r *PromRegistry) WriteTo(w io.Writer) (int64, error) {
	r.mu.RLock()
	type entry struct {
		name string
		kind string
		c    *PromCounter
		g    *PromGauge
		h    *PromHistogram
	}
	entries := make([]entry, 0, len(r.counters)+len(r.gauges)+len(r.histograms))
	for name, g := range r.gauges {
		entries = append(entries, entry{name: name, kind: "gauge", g: g})
	}
	for name, c := range r.counters {
		entries = append(entries, entry{name: name, kind: "counter", c: c})
	}
	for name, h := range r.histograms {
		entries = append(entries, entry{name: name, kind: "histogram", h: h})
	}
	r.mu.RUnlock()

	sort.Slice(entries, func(i, j int) bool { return entries[i].name < entries[j].name })

	var buf strings.Builder
	for _, e := range entries {
		switch e.kind {
		case "gauge":
			writeHelpAndType(&buf, e.g.name, e.g.help, "gauge")
			_, _ = fmt.Fprintf(&buf, "%s %d\n", e.g.name, e.g.Value())
		case "counter":
			writeHelpAndType(&buf, e.c.name, e.c.help, "counter")
			_, _ = fmt.Fprintf(&buf, "%s %d\n", e.c.name, e.c.Value())
		case "histogram":
			writeHelpAndType(&buf, e.h.name, e.h.help, "histogram")
			bounds, cum, count, sum := e.h.Snapshot()
			for i, bound := range bounds {
				_, _ = fmt.Fprintf(&buf, "%s_bucket{le=\"%s\"} %d\n", e.h.name, formatFloat(bound), cum[i])
			}
			_, _ = fmt.Fprintf(&buf, "%s_bucket{le=\"+Inf\"} %d\n", e.h.name, count)
			_, _ = fmt.Fprintf(&buf, "%s_sum %s\n", e.h.name, formatFloat(sum))
			_, _ = fmt.Fprintf(&buf, "%s_count %d\n", e.h.name, count)
		}
	}

	n, err := io.WriteString(w, buf.String())
	return int64(n), err
}

// Handler returns an http.Handler that serves the Prometheus /metrics endpoint.
func (r *PromRegistry) Handler() http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
		if req.Method != http.MethodGet && req.Method != http.MethodHead {
			w.Header().Set("Allow", "GET, HEAD")
			http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
			return
		}
		w.Header().Set("Content-Type", PromContentType)
		w.WriteHeader(http.StatusOK)
		if req.Method == http.MethodHead {
			return
		}
		_, _ = r.WriteTo(w)
	})
}

func writeHelpAndType(b *strings.Builder, name, help, typ string) {
	if help != "" {
		escaped := strings.NewReplacer(`\`, `\\`, "\n", `\n`).Replace(help)
		_, _ = fmt.Fprintf(b, "# HELP %s %s\n", name, escaped)
	}
	_, _ = fmt.Fprintf(b, "# TYPE %s %s\n", name, typ)
}

func formatFloat(v float64) string {
	return strconv.FormatFloat(v, 'g', -1, 64)
}
