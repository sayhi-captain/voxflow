package vad

import (
	"math"
	"math/rand"
	"testing"

	"github.com/sayhi-captain/voxflow/internal/audio"
)

// tone fills a block with a 200 Hz sine of the given amplitude (0..1) plus a
// little noise, starting at absolute sample index start.
func tone(dst []int16, start int64, amp float64, rng *rand.Rand) {
	for i := range dst {
		t := float64(start+int64(i)) / audio.SampleRate
		v := amp*math.Sin(2*math.Pi*200*t) + 0.0005*rng.NormFloat64()
		dst[i] = int16(v * 32767)
	}
}

// run feeds `blocks` blocks where speech[i] says whether block i is speech.
func run(t *testing.T, speech []bool) (starts, ends []int64, decided []int64) {
	t.Helper()
	eng := NewEngine(NewEnergyModel(-40, 3), DefaultConfig())
	rng := rand.New(rand.NewSource(1))
	buf := make([]int16, audio.VADBlock)
	for i, sp := range speech {
		pts := int64(i * audio.VADBlock)
		amp := 0.0
		if sp {
			amp = 0.2
		}
		tone(buf, pts, amp, rng)
		res := eng.ProcessTick([]Block{{Session: 7, PtsSamples: pts, Samples: buf}})
		switch res[0].Event {
		case EventSpeechStart:
			starts = append(starts, res[0].EventTs)
		case EventSpeechEnd:
			ends = append(ends, res[0].EventTs)
			decided = append(decided, pts+audio.VADBlock)
		}
	}
	return
}

func pattern(parts ...[2]int) []bool { // {count, 1=speech|0=silence}
	var out []bool
	for _, p := range parts {
		for i := 0; i < p[0]; i++ {
			out = append(out, p[1] == 1)
		}
	}
	return out
}

func TestSpeechStartAndAcousticEnd(t *testing.T) {
	// 5 silent, 10 speech (blocks 5..14), 10 silent.
	starts, ends, decided := run(t, pattern([2]int{5, 0}, [2]int{10, 1}, [2]int{10, 0}))
	if len(starts) != 1 || starts[0] != 5*audio.VADBlock {
		t.Fatalf("starts = %v", starts)
	}
	if len(ends) != 1 || ends[0] != 15*audio.VADBlock {
		t.Fatalf("acoustic end = %v, want %d", ends, 15*audio.VADBlock)
	}
	// 64 ms hangover = 2 blocks, so the decision lands 2 blocks after the
	// acoustic end while the event timestamp stays at acoustic truth.
	if decided[0] != 17*audio.VADBlock {
		t.Fatalf("decision at %d, want %d", decided[0], 17*audio.VADBlock)
	}
}

func TestShortDipIsBridgedByHangover(t *testing.T) {
	// A single silent block inside speech must not split the segment.
	starts, ends, _ := run(t, pattern([2]int{3, 1}, [2]int{1, 0}, [2]int{3, 1}, [2]int{6, 0}))
	if len(starts) != 1 || len(ends) != 1 {
		t.Fatalf("starts=%v ends=%v", starts, ends)
	}
	if ends[0] != 7*audio.VADBlock {
		t.Fatalf("end = %d, want %d", ends[0], 7*audio.VADBlock)
	}
}

func TestTwoSegmentsWhenGapExceedsHangover(t *testing.T) {
	starts, ends, _ := run(t, pattern([2]int{3, 1}, [2]int{5, 0}, [2]int{3, 1}, [2]int{5, 0}))
	if len(starts) != 2 || len(ends) != 2 {
		t.Fatalf("starts=%v ends=%v", starts, ends)
	}
	if starts[1] != 8*audio.VADBlock || ends[0] != 3*audio.VADBlock {
		t.Fatalf("starts=%v ends=%v", starts, ends)
	}
}

func TestQuietBackgroundIsNotSpeech(t *testing.T) {
	starts, _, _ := run(t, pattern([2]int{50, 0}))
	if len(starts) != 0 {
		t.Fatalf("false start: %v", starts)
	}
}

func TestSessionsAreIndependent(t *testing.T) {
	eng := NewEngine(NewEnergyModel(-40, 3), DefaultConfig())
	rng := rand.New(rand.NewSource(2))
	a := make([]int16, audio.VADBlock)
	b := make([]int16, audio.VADBlock)
	tone(a, 0, 0.2, rng)
	tone(b, 0, 0, rng)
	res := eng.ProcessTick([]Block{{Session: 1, PtsSamples: 0, Samples: a}, {Session: 2, PtsSamples: 0, Samples: b}})
	if res[0].Event != EventSpeechStart || res[1].Event != EventNone || !res[0].Speaking || res[1].Speaking {
		t.Fatalf("res = %+v", res)
	}
	eng.Release(1)
	res = eng.ProcessTick([]Block{{Session: 1, PtsSamples: audio.VADBlock, Samples: a}})
	if res[0].Event != EventSpeechStart {
		t.Fatal("released session should start fresh")
	}
}

func TestEnergyModelHissAttenuation(t *testing.T) {
	m := NewEnergyModel(-40, 3)
	hiss := make([]int16, audio.VADBlock)
	smooth := make([]int16, audio.VADBlock)
	for i := range hiss {
		// Alternating sign at -36 dBFS: ZCR ~1.0, quiet.
		v := int16(500)
		if i%2 == 1 {
			v = -500
		}
		hiss[i] = v
		smooth[i] = 500
	}
	ph := m.blockProb(hiss)
	ps := m.blockProb(smooth)
	if !(ph < ps/1.5) {
		t.Fatalf("hiss prob %v not attenuated vs smooth %v", ph, ps)
	}
}

func TestProcessTickAllocs(t *testing.T) {
	eng := NewEngine(NewEnergyModel(-40, 3), DefaultConfig())
	rng := rand.New(rand.NewSource(3))
	const n = 32
	batch := make([]Block, n)
	for i := range batch {
		s := make([]int16, audio.VADBlock)
		tone(s, 0, 0.1, rng)
		batch[i] = Block{Session: uint32(i), Samples: s}
	}
	eng.ProcessTick(batch) // warm: creates per-session state
	if a := testing.AllocsPerRun(500, func() { eng.ProcessTick(batch) }); a != 0 {
		t.Fatalf("ProcessTick allocs/op = %v, want 0", a)
	}
}

func BenchmarkEnergyTick32Sessions(b *testing.B) {
	eng := NewEngine(NewEnergyModel(-40, 3), DefaultConfig())
	rng := rand.New(rand.NewSource(4))
	batch := make([]Block, 32)
	for i := range batch {
		s := make([]int16, audio.VADBlock)
		tone(s, 0, 0.1, rng)
		batch[i] = Block{Session: uint32(i), Samples: s}
	}
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		eng.ProcessTick(batch)
	}
}

func TestMinSpeechRejectsShortTransients(t *testing.T) {
	cfg := DefaultConfig()
	cfg.MinSpeechMs = 96 // 3 blocks
	eng := NewEngine(NewEnergyModel(-40, 3), cfg)
	rng := rand.New(rand.NewSource(1))
	buf := make([]int16, audio.VADBlock)
	var starts, ends []int64
	feed := func(i int, speech bool) {
		pts := int64(i * audio.VADBlock)
		amp := 0.0
		if speech {
			amp = 0.2
		}
		tone(buf, pts, amp, rng)
		r := eng.ProcessTick([]Block{{Session: 1, PtsSamples: pts, Samples: buf}})[0]
		switch r.Event {
		case EventSpeechStart:
			starts = append(starts, r.EventTs)
		case EventSpeechEnd:
			ends = append(ends, r.EventTs)
		}
	}
	// 1-block and 2-block clicks, then a real 10-block utterance at block 20.
	pat := pattern([2]int{3, 0}, [2]int{1, 1}, [2]int{5, 0}, [2]int{2, 1}, [2]int{9, 0}, [2]int{10, 1}, [2]int{10, 0})
	for i, sp := range pat {
		feed(i, sp)
	}
	if len(starts) != 1 || starts[0] != 20*audio.VADBlock {
		t.Fatalf("starts = %v, want one at block 20 (back-dated to the first speech block)", starts)
	}
	if len(ends) != 1 || ends[0] != 30*audio.VADBlock {
		t.Fatalf("ends = %v, want one at block 30", ends)
	}
}

func TestMinSpeechZeroKeepsFirstBlockOnset(t *testing.T) {
	starts, _, _ := run(t, pattern([2]int{3, 0}, [2]int{1, 1}, [2]int{10, 0}))
	if len(starts) != 1 {
		t.Fatalf("default config must still report a 1-block onset, got %v", starts)
	}
}

func TestNewModelStrategies(t *testing.T) {
	m, err := NewModel(StrategyEnergy, EnergyConfig{CenterDB: -28, SlopeDB: 3})
	if err != nil || m == nil {
		t.Fatalf("energy strategy failed: m=%v err=%v", m, err)
	}
	if _, err := NewModel(StrategySilero, EnergyConfig{}); err == nil {
		t.Fatal("silero placeholder should return ErrModelNotImplemented")
	}
	if _, err := NewModel("unknown", EnergyConfig{}); err == nil {
		t.Fatal("unknown strategy should error")
	}
}
