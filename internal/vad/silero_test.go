package vad

import (
	"errors"
	"math"
	"testing"
)

type fakeSileroRunner struct {
	calls int
	prob  float32
	err   error
}

func (f *fakeSileroRunner) RunStep(input []float32, state []float32) (float32, error) {
	if len(input) != sileroInputSamples || len(state) != sileroStateLen {
		panic("unexpected Silero tensor shape")
	}
	f.calls++
	if f.err != nil {
		return 0, f.err
	}
	state[0] = float32(f.calls)
	return f.prob, nil
}

func (f *fakeSileroRunner) Close() error { return nil }

func TestSileroModelContextAndSessionRelease(t *testing.T) {
	r := &fakeSileroRunner{prob: 0.88}
	m := NewSileroModelWithRunner(r)
	defer func() { _ = m.Close() }()

	blk := make([]int16, sileroChunkSamples)
	blk[sileroChunkSamples-1] = 16384 // 0.5 normalized
	out := make([]float32, 1)

	m.Probs([]Block{{Session: 42, Samples: blk}}, out)
	if out[0] != 0.88 || r.calls != 1 {
		t.Fatalf("out=%v calls=%d", out, r.calls)
	}
	if st := m.sessions[42]; st == nil || st.ctx[sileroContextSamples-1] != 0.5 || st.state[0] != 1 {
		t.Fatalf("unexpected session state after step 1")
	}

	m.Release(42)
	if _, ok := m.sessions[42]; ok {
		t.Fatal("session state not freed on Release")
	}
}

func TestSileroModelFallsBackToEnergyVADOnRunnerErrorAndNaN(t *testing.T) {
	loud := make([]int16, sileroChunkSamples)
	for i := range loud {
		if i%2 == 0 {
			loud[i] = 12000
		} else {
			loud[i] = -12000
		}
	}

	var gotErr error
	r := &fakeSileroRunner{err: errors.New("ort timeout")}
	m := NewSileroModelWithRunner(r).WithErrorCallback(func(err error) {
		gotErr = err
	})
	defer func() { _ = m.Close() }()

	out := make([]float32, 1)
	m.Probs([]Block{{Session: 1, Samples: loud}}, out)
	if gotErr == nil {
		t.Fatal("expected error callback on runner failure")
	}
	if m.Errors() != 1 {
		t.Fatalf("Errors() = %d, want 1", m.Errors())
	}
	if out[0] <= 0.5 {
		t.Fatalf("expected energy-VAD fallback prob > 0.5 on loud speech, got %v", out[0])
	}

	// Non-finite output must also trigger energy fallback rather than propagating NaN.
	gotErr = nil
	r.err = nil
	r.prob = float32(math.NaN())
	m.Probs([]Block{{Session: 1, Samples: loud}}, out)
	if gotErr == nil || m.Errors() != 2 {
		t.Fatalf("expected non-finite error callback, err=%v count=%d", gotErr, m.Errors())
	}
	if math.IsNaN(float64(out[0])) || out[0] <= 0.5 {
		t.Fatalf("expected energy-VAD fallback prob > 0.5 on NaN, got %v", out[0])
	}
}
