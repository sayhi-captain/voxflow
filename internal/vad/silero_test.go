package vad

import "testing"

type fakeSileroRunner struct {
	calls int
	prob  float32
}

func (f *fakeSileroRunner) RunStep(input []float32, state []float32) (float32, error) {
	if len(input) != sileroInputSamples || len(state) != sileroStateLen {
		panic("unexpected Silero tensor shape")
	}
	f.calls++
	state[0] = float32(f.calls)
	return f.prob, nil
}

func (f *fakeSileroRunner) Close() error { return nil }

func TestSileroModelContextAndSessionRelease(t *testing.T) {
	r := &fakeSileroRunner{prob: 0.88}
	m := NewSileroModelWithRunner(r)
	defer m.Close()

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
