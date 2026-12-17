package vad

import "github.com/sayhi-captain/voxflow/internal/audio"

// tracker applies hysteresis and the min-silence hangover to a probability
// stream for one session.
type tracker struct {
	speaking      bool
	silentBlocks  int
	lastSpeechEnd int64
	// onset candidate: consecutive positive blocks not yet confirmed as speech
	pendingBlocks int
	pendingStart  int64
}

func (t *tracker) step(cfg Config, hangoverBlocks, minSpeechBlocks int, pts int64, p float32) (EventKind, int64) {
	blockEnd := pts + audio.VADBlock
	if !t.speaking {
		if p < cfg.PosThreshold {
			t.pendingBlocks = 0
			return EventNone, 0
		}
		if t.pendingBlocks == 0 {
			t.pendingStart = pts
		}
		t.pendingBlocks++
		if t.pendingBlocks < minSpeechBlocks {
			return EventNone, 0
		}
		t.pendingBlocks = 0
		t.speaking = true
		t.silentBlocks = 0
		t.lastSpeechEnd = blockEnd
		return EventSpeechStart, t.pendingStart
	}
	if p >= cfg.NegThreshold {
		t.silentBlocks = 0
		t.lastSpeechEnd = blockEnd
		return EventNone, 0
	}
	t.silentBlocks++
	if t.silentBlocks >= hangoverBlocks {
		t.speaking = false
		t.silentBlocks = 0
		return EventSpeechEnd, t.lastSpeechEnd
	}
	return EventNone, 0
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
		ev, ts := t.step(e.cfg, e.hangoverBlocks, e.minSpeechBlocks, b.PtsSamples, probs[i])
		out[i] = Result{
			Session:    b.Session,
			PtsSamples: b.PtsSamples,
			Prob:       probs[i],
			Event:      ev,
			EventTs:    ts,
			Speaking:   t.speaking,
		}
	}
	return out
}

// Release implements Engine.
func (e *TickEngine) Release(session uint32) {
	delete(e.state, session)
	e.model.Release(session)
}
