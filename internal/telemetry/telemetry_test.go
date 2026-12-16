package telemetry

import (
	"bytes"
	"math"
	"path/filepath"
	"reflect"
	"testing"
)

func TestJSONLRoundTrip(t *testing.T) {
	tl := NewTimeline()
	tl.Emit(Event{Type: VADSpeechStart, Session: 1, TsSamples: 512, TurnID: 1})
	tl.Emit(Event{Type: TTSFirstAudio, Session: 1, TsSamples: 9000, TurnID: 1, GenID: 2, LatencyMs: 531.25,
		Payload: map[string]any{"s1_ms": 500.0}})
	var buf bytes.Buffer
	if err := WriteJSONL(&buf, tl.Events()); err != nil {
		t.Fatal(err)
	}
	got, err := ReadJSONL(&buf)
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(got, tl.Events()) {
		t.Fatalf("round trip mismatch:\n got %+v\nwant %+v", got, tl.Events())
	}
	if Count(got, TTSFirstAudio) != 1 {
		t.Fatal("Count wrong")
	}
}

func TestPercentileNearestRank(t *testing.T) {
	xs := []float64{50, 10, 40, 20, 30}
	cases := map[float64]float64{0: 10, 0.5: 30, 0.95: 50, 1: 50, 0.2: 10, 0.21: 20}
	for q, want := range cases {
		if got := Percentile(xs, q); got != want {
			t.Errorf("P%v = %v, want %v", q, got, want)
		}
	}
	if !math.IsNaN(Percentile(nil, 0.5)) {
		t.Error("empty should be NaN")
	}
	if xs[0] != 50 {
		t.Error("input was mutated")
	}
}

func TestHistogramQuantile(t *testing.T) {
	h := NewHistogram(1, 100)
	for i := 0; i < 100; i++ {
		h.Observe(float64(i) + 0.5)
	}
	if h.Count() != 100 {
		t.Fatalf("count = %d", h.Count())
	}
	if q := h.Quantile(0.5); q != 50 {
		t.Fatalf("P50 = %v, want 50", q)
	}
	if q := h.Quantile(0.99); q != 99 {
		t.Fatalf("P99 = %v, want 99", q)
	}
	h.Observe(1e9) // overflow bucket
	if h.Max() != 1e9 {
		t.Fatalf("max = %v", h.Max())
	}
}

func TestHistogramObserveAllocs(t *testing.T) {
	h := NewHistogram(0.1, 1000)
	if a := testing.AllocsPerRun(1000, func() { h.Observe(1.234) }); a != 0 {
		t.Fatalf("Observe allocs = %v", a)
	}
}

func TestManifestDegradeAndWrite(t *testing.T) {
	m := NewManifest()
	if m.Quality != QualityOK || m.Hardware.NumCPU == 0 || m.GitSHA == "" {
		t.Fatalf("bad defaults: %+v", m)
	}
	m.Degrade("AudioDropped")
	if m.Quality != QualityDegraded || len(m.DegradedReasons) != 1 {
		t.Fatalf("degrade not recorded: %+v", m)
	}
	if err := m.WriteFile(filepath.Join(t.TempDir(), "run_manifest.json")); err != nil {
		t.Fatal(err)
	}
}
