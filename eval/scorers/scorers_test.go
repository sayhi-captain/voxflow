package scorers

import (
	"math"
	"testing"

	"github.com/sayhi-captain/voxflow/eval/dataset"
	"github.com/sayhi-captain/voxflow/internal/telemetry"
)

func ev(typ telemetry.EventType, tsMs float64, payload map[string]any) telemetry.Event {
	return telemetry.Event{Type: typ, TsSamples: int64(tsMs * 16), Payload: payload}
}

func approx(t *testing.T, name string, got *float64, want float64) {
	t.Helper()
	if got == nil || math.Abs(*got-want) > 1e-9 {
		t.Fatalf("%s = %v, want %v", name, got, want)
	}
}

func TestPIRAndResponseGap(t *testing.T) {
	ann := &dataset.Annotation{Spans: []dataset.Span{
		{Type: "pause", StartMs: 1000, EndMs: 2000}, // agent talks inside it
		{Type: "pause", StartMs: 3000, EndMs: 3400}, // agent stays quiet
		{Type: "eot", StartMs: 5000, EndMs: 5000},
	}}
	events := []telemetry.Event{
		ev(telemetry.TurnCommitted, 1500, nil),
		ev(telemetry.TTSFirstAudio, 1525, nil),
		ev(telemetry.TTSCompleted, 1700, nil),
		ev(telemetry.TurnCommitted, 5500, nil),
		ev(telemetry.TTSFirstAudio, 5530, nil),
	}
	fs := ScoreFile(Input{Ann: ann, Events: events, WMinMs: 200})
	if fs.PauseSpans != 2 || fs.PrematureAudio != 1 || fs.PrematureCommit != 1 {
		t.Fatalf("pause scoring = %+v", fs)
	}
	if len(fs.ResponseGapsMs) != 1 || fs.ResponseGapsMs[0] != 530 {
		t.Fatalf("gaps = %v, want [530]", fs.ResponseGapsMs)
	}
	if len(fs.ExcessWaitMs) != 1 || fs.ExcessWaitMs[0] != 300 { // 500 - 200
		t.Fatalf("excess = %v, want [300]", fs.ExcessWaitMs)
	}
	sum := Aggregate([]FileScore{fs})
	approx(t, "PIR", sum.PIR, 0.5)
	approx(t, "gap P50", sum.ResponseGapP50, 530)
	if sum.FBR != nil || sum.InterruptionRecall != nil {
		t.Fatal("ratios with zero denominators must be nil")
	}
}

func TestNoResponseCounted(t *testing.T) {
	ann := &dataset.Annotation{Spans: []dataset.Span{{Type: "eot", StartMs: 1000, EndMs: 1000}}}
	fs := ScoreFile(Input{Ann: ann})
	if fs.NoResponse != 1 || len(fs.ResponseGapsMs) != 0 {
		t.Fatalf("%+v", fs)
	}
}

func TestAudioBeforeEOTDoesNotCountAsResponse(t *testing.T) {
	ann := &dataset.Annotation{Spans: []dataset.Span{{Type: "eot", StartMs: 4000, EndMs: 4000}}}
	events := []telemetry.Event{ev(telemetry.TTSFirstAudio, 3000, nil), ev(telemetry.TTSFirstAudio, 4600, nil)}
	fs := ScoreFile(Input{Ann: ann, Events: events})
	if len(fs.ResponseGapsMs) != 1 || fs.ResponseGapsMs[0] != 600 {
		t.Fatalf("gaps = %v", fs.ResponseGapsMs)
	}
}

func TestBargeInMetrics(t *testing.T) {
	ann := &dataset.Annotation{Spans: []dataset.Span{
		{Type: "backchannel", StartMs: 2000, EndMs: 2300}, // agent speaking, cancelled -> false barge-in
		{Type: "noise", StartMs: 4000, EndMs: 4200},       // agent speaking, not cancelled
		{Type: "backchannel", StartMs: 100, EndMs: 300},   // agent silent: not counted
		{Type: "interrupt", StartMs: 6000, EndMs: 7000},   // cancelled within 1 s -> stopped
		{Type: "interrupt", StartMs: 9000, EndMs: 9500},   // never cancelled -> missed
	}}
	events := []telemetry.Event{
		ev(telemetry.TTSFirstAudio, 1000, nil),
		ev(telemetry.TTSCancelled, 2400, map[string]any{"reason": "barge_in"}),
		ev(telemetry.TTSFirstAudio, 3000, nil),
		ev(telemetry.TTSCompleted, 5000, nil),
		ev(telemetry.TTSFirstAudio, 5500, nil),
		ev(telemetry.TTSCancelled, 6450, map[string]any{"reason": "barge_in"}),
		ev(telemetry.TTSFirstAudio, 8000, nil),
	}
	fs := ScoreFile(Input{Ann: ann, Events: events, TIntMs: 1000})
	if fs.QuietSpans != 2 || fs.FalseBargeIns != 1 {
		t.Fatalf("quiet=%d false=%d", fs.QuietSpans, fs.FalseBargeIns)
	}
	if fs.InterruptSpans != 2 || fs.InterruptsStopped != 1 {
		t.Fatalf("interrupts=%d stopped=%d", fs.InterruptSpans, fs.InterruptsStopped)
	}
	sum := Aggregate([]FileScore{fs})
	approx(t, "FBR", sum.FBR, 0.5)
	approx(t, "recall", sum.InterruptionRecall, 0.5)
}

func TestLateContinuationCancelIsNotABargeIn(t *testing.T) {
	ann := &dataset.Annotation{Spans: []dataset.Span{{Type: "noise", StartMs: 1000, EndMs: 1200}}}
	events := []telemetry.Event{
		ev(telemetry.TTSFirstAudio, 500, nil),
		ev(telemetry.TTSCancelled, 1100, map[string]any{"reason": "late_continuation"}),
	}
	fs := ScoreFile(Input{Ann: ann, Events: events})
	// The cancel ends the speaking interval but is not counted as a barge-in.
	if fs.FalseBargeIns != 0 {
		t.Fatalf("late continuation counted as false barge-in: %+v", fs)
	}
}

func TestAggregatePoolsSamples(t *testing.T) {
	a := FileScore{PauseSpans: 3, PrematureAudio: 1, ResponseGapsMs: []float64{100, 200}}
	b := FileScore{PauseSpans: 1, PrematureAudio: 1, ResponseGapsMs: []float64{300, 400}}
	s := Aggregate([]FileScore{a, b})
	approx(t, "PIR", s.PIR, 0.5)
	approx(t, "P50", s.ResponseGapP50, 200)
	approx(t, "P95", s.ResponseGapP95, 400)
	if s.Files != 2 {
		t.Fatal("files")
	}
}
