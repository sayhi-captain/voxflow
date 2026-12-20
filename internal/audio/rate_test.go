package audio

import (
	"math"
	"testing"
)

func rateTone(hz, rate, n int, amp float64) []int16 {
	out := make([]int16, n)
	for i := range out {
		out[i] = int16(amp * math.Sin(2*math.Pi*float64(hz)*float64(i)/float64(rate)))
	}
	return out
}

func rateRMS(s []int16) float64 {
	var a float64
	for _, v := range s {
		a += float64(v) * float64(v)
	}
	return math.Sqrt(a / float64(len(s)))
}

func TestResamplerPreservesToneAndLength(t *testing.T) {
	for _, tc := range []struct{ in, out int }{{48000, 16000}, {16000, 48000}, {8000, 16000}, {16000, 24000}, {44100, 16000}, {16000, 8000}} {
		r := NewResampler(tc.in, tc.out)
		src := rateTone(440, tc.in, tc.in, 10000) // 1 s
		var got []int16
		for i := 0; i < len(src); i += tc.in / 50 { // 20 ms packets
			got = append(got, r.Process(src[i:i+tc.in/50])...)
		}
		if d := len(got) - tc.out; d < -64 || d > 64 {
			t.Fatalf("%d->%d: got %d samples, want ~%d", tc.in, tc.out, len(got), tc.out)
		}
		mid := got[len(got)/4 : 3*len(got)/4]
		if rr := rateRMS(mid); math.Abs(rr-10000/math.Sqrt2) > 250 {
			t.Fatalf("%d->%d: rms %.0f, want ~7071", tc.in, tc.out, rr)
		}
	}
}

func TestResamplerRejectsAliasing(t *testing.T) {
	r := NewResampler(48000, 16000)
	got := r.Process(rateTone(12000, 48000, 9600, 10000)) // above the 8 kHz output Nyquist
	if rr := rateRMS(got[len(got)/4:]); rr > 300 {
		t.Fatalf("12 kHz tone leaked after downsample: rms %.0f", rr)
	}
}

func TestResamplerPassthrough(t *testing.T) {
	in := []int16{1, 2, 3}
	if got := NewResampler(16000, 16000).Process(in); &got[0] != &in[0] {
		t.Fatal("equal rates should pass through")
	}
}
