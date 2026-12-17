package vad

import (
	"math"

	"github.com/sayhi-captain/voxflow/internal/audio"
)

// tracker applies hysteresis and the min-silence hangover to a probability
// stream for one session.
type tracker struct {
	speaking      bool
	silentBlocks  int
	speechStart   int64
	lastSpeechEnd int64
	peakDB        float64
	// onset candidate: consecutive positive blocks not yet confirmed as speech
	pendingBlocks int
	pendingStart  int64
	pendingPeakDB float64
}

func blockPeakDB(samples []int16) float64 {
	var peak int32
	for _, s := range samples {
		v := int32(s)
		if v < 0 {
			v = -v
		}
		if v > peak {
			peak = v
		}
	}
	if peak == 0 {
		return -120.0
	}
	return 20 * math.Log10(float64(peak)/32768.0)
}

func (t *tracker) step(cfg Config, hangoverBlocks, minSpeechBlocks int, pts int64, p float32, db float64) (ev EventKind, ts int64, speechMs, peakDB float64) {
	blockEnd := pts + audio.VADBlock
	if !t.speaking {
		return t.stepSilent(cfg, minSpeechBlocks, pts, blockEnd, p, db)
	}
	return t.stepSpeaking(cfg, hangoverBlocks, blockEnd, p, db)
}

func (t *tracker) stepSilent(cfg Config, minSpeechBlocks int, pts, blockEnd int64, p float32, db float64) (EventKind, int64, float64, float64) {
	if p < cfg.PosThreshold {
		if t.pendingBlocks == 0 || p < cfg.NegThreshold {
			t.pendingBlocks = 0
			return EventNone, 0, 0, 0
		}
		// Keep onset alive across a brief syllable dip within hysteresis band.
		if db > t.pendingPeakDB {
			t.pendingPeakDB = db
		}
		return EventNone, 0, 0, 0
	}
	if t.pendingBlocks == 0 {
		t.pendingStart = pts
		t.pendingPeakDB = db
	} else if db > t.pendingPeakDB {
		t.pendingPeakDB = db
	}
	t.pendingBlocks++
	if t.pendingBlocks < minSpeechBlocks {
		return EventNone, 0, 0, 0
	}
	t.pendingBlocks = 0
	t.speaking = true
	t.silentBlocks = 0
	t.speechStart = t.pendingStart
	t.lastSpeechEnd = blockEnd
	t.peakDB = t.pendingPeakDB
	return EventSpeechStart, t.pendingStart, 0, 0
}

func (t *tracker) stepSpeaking(cfg Config, hangoverBlocks int, blockEnd int64, p float32, db float64) (EventKind, int64, float64, float64) {
	if p >= cfg.NegThreshold {
		t.silentBlocks = 0
		t.lastSpeechEnd = blockEnd
		if db > t.peakDB {
			t.peakDB = db
		}
		return EventNone, 0, 0, 0
	}
	t.silentBlocks++
	if t.silentBlocks >= hangoverBlocks {
		t.speaking = false
		t.silentBlocks = 0
		durMs := float64(t.lastSpeechEnd-t.speechStart) * 1000.0 / float64(audio.SampleRate)
		return EventSpeechEnd, t.lastSpeechEnd, durMs, t.peakDB
	}
	return EventNone, 0, 0, 0
}

// TickEngine adapts a Model + hysteresis into the tick-batched Engine.
type TickEngine struct {
	model           Model
	cfg             Config
	hangoverBlocks  int
	minSpeechBlocks int
	state           map[uint32]*tracker
	probs           []float32
	out             []Result
}

// NewEngine wraps model with hysteresis cfg.
func NewEngine(model Model, cfg Config) *TickEngine {
	h := (cfg.MinSilenceMs + blockMs - 1) / blockMs
	if h < 1 {
		h = 1
	}
	m := (cfg.MinSpeechMs + blockMs - 1) / blockMs
	if m < 1 {
		m = 1
	}
	return &TickEngine{model: model, cfg: cfg, hangoverBlocks: h, minSpeechBlocks: m, state: make(map[uint32]*tracker)}
}

// ProcessTick implements Engine. After warm-up (all sessions seen, scratch
// slices grown) it performs no allocations.
func (e *TickEngine) ProcessTick(batch []Block) []Result {
	if cap(e.probs) < len(batch) {
		e.probs = make([]float32, len(batch))
		e.out = make([]Result, len(batch))
	}
	probs := e.probs[:len(batch)]
	out := e.out[:len(batch)]
	e.model.Probs(batch, probs)
	for i := range batch {
		b := &batch[i]
		t := e.state[b.Session]
		if t == nil {
			t = &tracker{}
			e.state[b.Session] = t
		}
		db := blockPeakDB(b.Samples)
		ev, ts, speechMs, peakDB := t.step(e.cfg, e.hangoverBlocks, e.minSpeechBlocks, b.PtsSamples, probs[i], db)
		out[i] = Result{
			Session:    b.Session,
			PtsSamples: b.PtsSamples,
			Prob:       probs[i],
			Event:      ev,
			EventTs:    ts,
			Speaking:   t.speaking,
			SpeechMs:   speechMs,
			PeakDB:     peakDB,
		}
	}
	return out
}

// Release implements Engine.
func (e *TickEngine) Release(session uint32) {
	delete(e.state, session)
	e.model.Release(session)
}
