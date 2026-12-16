// Package synth generates a seeded, synthetic pause set: speech-like bursts
// separated by controlled within-turn pauses, followed by a true end of turn.
//
// This is a plumbing and regression fixture (it lets Phase 0 produce PIR and
// Response Gap numbers with no recordings and no models). It is NOT a
// substitute for the human/TTS recordings of design 7.4 and its absolute
// numbers must not be used to freeze acceptance gates.
package synth

import (
	"encoding/json"
	"fmt"
	"math"
	"math/rand"
	"os"
	"path/filepath"

	"github.com/sayhi-captain/voxflow/eval/dataset"
	"github.com/sayhi-captain/voxflow/internal/audio"
)

// Params controls generation.
type Params struct {
	OutDir string
	N      int // number of files; each holds >=1 pause and exactly 1 eot
	Seed   int64
	Lang   string

	// Pause durations are uniform in [MinPauseMs, MaxPauseMs].
	MinPauseMs, MaxPauseMs int
	TailMs                 int // trailing silence after the last word
}

// Defaults fills unset fields.
func (p *Params) Defaults() {
	if p.N == 0 {
		p.N = 300
	}
	if p.Lang == "" {
		p.Lang = "en-US"
	}
	if p.MinPauseMs == 0 {
		p.MinPauseMs = 250
	}
	if p.MaxPauseMs == 0 {
		p.MaxPauseMs = 1600
	}
	if p.TailMs == 0 {
		p.TailMs = 2500
	}
}

const msSamples = audio.SampleRate / 1000 // 16 samples per ms

// Generate writes case-NNNN.wav/.json and manifest.json into p.OutDir and
// returns the manifest path.
func Generate(p Params) (string, error) {
	p.Defaults()
	if p.MinPauseMs > p.MaxPauseMs {
		return "", fmt.Errorf("synth: min pause %d > max pause %d", p.MinPauseMs, p.MaxPauseMs)
	}
	if err := os.MkdirAll(p.OutDir, 0o755); err != nil {
		return "", err
	}
	rng := rand.New(rand.NewSource(p.Seed))
	man := dataset.Manifest{
		Name:      fmt.Sprintf("pause-set-synth-%s-seed%d", p.Lang, p.Seed),
		Lang:      p.Lang,
		Synthetic: true,
	}
	for i := 1; i <= p.N; i++ {
		id := fmt.Sprintf("case-%04d", i)
		pcm, ann := makeCase(rng, p, id+".wav")
		if err := audio.SaveWAV(filepath.Join(p.OutDir, id+".wav"), pcm, audio.SampleRate); err != nil {
			return "", err
		}
		if err := writeJSON(filepath.Join(p.OutDir, id+".json"), ann); err != nil {
			return "", err
		}
		man.Items = append(man.Items, dataset.Item{ID: id, Annotation: id + ".json"})
	}
	mp := filepath.Join(p.OutDir, "manifest.json")
	return mp, writeJSON(mp, man)
}

func writeJSON(path string, v any) error {
	b, err := json.MarshalIndent(v, "", "  ")
	if err != nil {
		return err
	}
	return os.WriteFile(path, append(b, '\n'), 0o644)
}

func makeCase(rng *rand.Rand, p Params, wav string) ([]int16, dataset.Annotation) {
	ann := dataset.Annotation{Audio: wav, Lang: p.Lang}
	var pcm []int16
	silence := func(ms int) {
		for i := 0; i < ms*msSamples; i++ {
			pcm = append(pcm, noiseSample(rng))
		}
	}
	chunks := 2 + rng.Intn(3) // 2..4 speech chunks => 1..3 pauses
	f0 := 100 + rng.Float64()*100
	silence(300 + rng.Intn(300)) // leading silence
	for c := 0; c < chunks; c++ {
		dur := 600 + rng.Intn(900)
		pcm = appendSpeech(pcm, rng, dur, f0)
		endMs := len(pcm) / msSamples
		if c == chunks-1 {
			ann.Spans = append(ann.Spans, dataset.Span{Type: dataset.SpanEOT, StartMs: int64(endMs), EndMs: int64(endMs)})
			break
		}
		pause := p.MinPauseMs + rng.Intn(p.MaxPauseMs-p.MinPauseMs+1)
		silence(pause)
		ann.Spans = append(ann.Spans, dataset.Span{
			Type: dataset.SpanPause, StartMs: int64(endMs), EndMs: int64(endMs + pause),
		})
	}
	silence(p.TailMs)
	return pcm, ann
}

// noiseSample is background noise at about -66 dBFS.
func noiseSample(rng *rand.Rand) int16 {
	return int16(rng.NormFloat64() * 0.0005 * 32767)
}

// appendSpeech adds durMs of voiced, syllable-modulated, harmonic-rich audio
// at about -20 dBFS (never below about -30 dBFS inside the burst), with 10 ms
// fades at the edges.
func appendSpeech(pcm []int16, rng *rand.Rand, durMs int, f0 float64) []int16 {
	n := durMs * msSamples
	fade := 10 * msSamples
	syl := 3.5 + rng.Float64()*2 // syllable rate in Hz
	phase := rng.Float64() * 2 * math.Pi
	for i := 0; i < n; i++ {
		t := float64(i) / audio.SampleRate
		env := 0.55 + 0.45*math.Abs(math.Sin(math.Pi*syl*t+phase)) // 0.55..1
		var v float64
		for h := 1; h <= 8; h++ {
			v += math.Sin(2*math.Pi*f0*float64(h)*t) / float64(h)
		}
		v = 0.1 * env * v
		v += 0.002 * rng.NormFloat64()
		g := 1.0
		if i < fade {
			g = float64(i) / float64(fade)
		} else if i >= n-fade {
			g = float64(n-1-i) / float64(fade)
		}
		pcm = append(pcm, int16(math.Max(-1, math.Min(1, v*g))*32767))
	}
	return pcm
}
