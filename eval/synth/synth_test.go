package synth

import (
	"testing"

	"github.com/sayhi-captain/voxflow/eval/dataset"
	"github.com/sayhi-captain/voxflow/internal/audio"
)

func TestGenerateIsDeterministicAndConsistent(t *testing.T) {
	gen := func() (string, *dataset.Manifest) {
		dir := t.TempDir()
		mp, err := Generate(Params{OutDir: dir, N: 12, Seed: 42})
		if err != nil {
			t.Fatal(err)
		}
		m, err := dataset.LoadManifest(mp)
		if err != nil {
			t.Fatal(err)
		}
		return dir, m
	}
	_, m1 := gen()
	_, m2 := gen()
	if m1.Hash != m2.Hash {
		t.Fatal("same seed produced different dataset hashes")
	}
	// A different seed must change the hash.
	dir3 := t.TempDir()
	mp3, _ := Generate(Params{OutDir: dir3, N: 12, Seed: 43})
	m3, _ := dataset.LoadManifest(mp3)
	if m3.Hash == m1.Hash {
		t.Fatal("seed ignored")
	}

	if !m1.Synthetic || len(m1.Items) != 12 {
		t.Fatalf("manifest = %+v", m1)
	}
	for _, it := range m1.Items {
		ld, err := m1.Resolve(it)
		if err != nil {
			t.Fatal(err)
		}
		pcm, err := audio.LoadWAV16k(ld.AudioPath)
		if err != nil {
			t.Fatal(err)
		}
		durMs := int64(len(pcm) / msSamples)
		eots := ld.Ann.Of(dataset.SpanEOT)
		if len(eots) != 1 {
			t.Fatalf("%s: %d eot spans, want 1", it.ID, len(eots))
		}
		if len(ld.Ann.Of(dataset.SpanPause)) < 1 {
			t.Fatalf("%s: no pause span", it.ID)
		}
		if eots[0].EndMs+2500 != durMs {
			t.Fatalf("%s: eot %d + tail != duration %d", it.ID, eots[0].EndMs, durMs)
		}
		// Pause spans must be silent and the audio around them loud.
		for _, p := range ld.Ann.Of(dataset.SpanPause) {
			mid := (p.StartMs + p.EndMs) / 2
			if rms(pcm[(mid-10)*msSamples:(mid+10)*msSamples]) > 200 {
				t.Fatalf("%s: pause at %d ms is not silent", it.ID, mid)
			}
			if rms(pcm[(p.StartMs-100)*msSamples:(p.StartMs-20)*msSamples]) < 1000 {
				t.Fatalf("%s: no speech before pause at %d ms", it.ID, p.StartMs)
			}
			if rms(pcm[(p.EndMs+20)*msSamples:(p.EndMs+100)*msSamples]) < 1000 {
				t.Fatalf("%s: no speech after pause at %d ms", it.ID, p.EndMs)
			}
		}
	}
}

func TestBadParams(t *testing.T) {
	if _, err := Generate(Params{OutDir: t.TempDir(), N: 1, MinPauseMs: 900, MaxPauseMs: 300}); err == nil {
		t.Fatal("expected error")
	}
}

func rms(s []int16) float64 {
	var sum float64
	for _, v := range s {
		sum += float64(v) * float64(v)
	}
	return sqrt(sum / float64(len(s)))
}
