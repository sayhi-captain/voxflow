package audio

import "math"

// Resampler converts a continuous mono PCM16 stream between arbitrary sample
// rates (8/16/24/44.1/48 kHz ...) with a Blackman-windowed sinc low-pass, so
// transports can negotiate their wire rate while the kernel stays at 16 kHz.
// It is stateful across Process calls and not safe for concurrent use.
type Resampler struct {
	inHz, outHz int
	step        float64   // input samples consumed per output sample
	half        int       // kernel half-width in input samples
	cutoff      float64   // normalized low-pass cutoff (<=1)
	kern        []float32 // sampled kernel, kernRes entries per input sample
	buf         []int16   // history + pending input
	pos         float64   // centre of the next output sample within buf
}

const (
	kernRes       = 256 // kernel table samples per input-sample interval
	zeroCrossings = 8   // sinc lobes on each side (per output-rate sample)
)

// NewResampler returns a converter from inHz to outHz. Equal rates yield a
// pass-through resampler.
func NewResampler(inHz, outHz int) *Resampler {
	r := &Resampler{inHz: inHz, outHz: outHz, step: float64(inHz) / float64(outHz), cutoff: 1}
	if inHz == outHz {
		return r
	}
	if outHz < inHz {
		r.cutoff = float64(outHz) / float64(inHz)
	}
	r.half = int(math.Ceil(zeroCrossings / r.cutoff))
	n := 2*r.half*kernRes + 2
	r.kern = make([]float32, n)
	for i := range r.kern {
		x := float64(i)/kernRes - float64(r.half)
		r.kern[i] = float32(r.cutoff * sinc(r.cutoff*x) * blackman(x, float64(r.half)))
	}
	r.Reset()
	return r
}

// Reset clears filter state (call after a discontinuity such as a barge-in flush).
func (r *Resampler) Reset() {
	if r.inHz == r.outHz {
		return
	}
	r.buf = append(r.buf[:0], make([]int16, r.half)...)
	r.pos = float64(r.half)
}

// Rates returns the configured input and output rates.
func (r *Resampler) Rates() (inHz, outHz int) { return r.inHz, r.outHz }

// Process consumes in and returns the newly available output samples. The
// returned slice is owned by the caller. For equal rates it returns in itself.
func (r *Resampler) Process(in []int16) []int16 {
	if r.inHz == r.outHz || len(in) == 0 {
		return in
	}
	r.buf = append(r.buf, in...)
	est := int(float64(len(in))/r.step) + 2
	out := make([]int16, 0, est)
	for {
		c := int(r.pos)
		if c+r.half >= len(r.buf) {
			break
		}
		var acc float64
		for k := c - r.half + 1; k <= c+r.half; k++ {
			x := float64(k) - r.pos // in [-half, half]
			acc += float64(r.buf[k]) * float64(r.kernAt(x+float64(r.half)))
		}
		out = append(out, clampInt16(math.Round(acc)))
		r.pos += r.step
	}
	// Drop consumed history, keeping `half` samples before the next centre.
	if drop := int(r.pos) - r.half; drop > 0 {
		n := copy(r.buf, r.buf[drop:])
		r.buf = r.buf[:n]
		r.pos -= float64(drop)
	}
	return out
}

// kernAt linearly interpolates the kernel table at offset u in [0, 2*half].
func (r *Resampler) kernAt(u float64) float32 {
	f := u * kernRes
	i := int(f)
	if i < 0 || i+1 >= len(r.kern) {
		return 0
	}
	t := float32(f - float64(i))
	return r.kern[i]*(1-t) + r.kern[i+1]*t
}

func sinc(x float64) float64 {
	if x == 0 {
		return 1
	}
	return math.Sin(math.Pi*x) / (math.Pi * x)
}

func blackman(x, half float64) float64 {
	if x <= -half || x >= half {
		return 0
	}
	t := (x + half) / (2 * half) // 0..1
	return 0.42 - 0.5*math.Cos(2*math.Pi*t) + 0.08*math.Cos(4*math.Pi*t)
}
