package audio

import "math"

const (
	// TelephonySampleRate is the narrowband PSTN / Twilio Media Streams sample rate.
	TelephonySampleRate = 8000

	mulawBias = 0x84
	mulawClip = 32635

	downsampleTaps = 21
	upsampleTaps   = 8
)

var (
	mulawDecodeTable [256]int16
	alawDecodeTable  [256]int16

	downsampleCoeffs [downsampleTaps]float64
	upsampleCoeffs   [upsampleTaps]float64
)

func init() {
	for i := 0; i < 256; i++ {
		mulawDecodeTable[i] = computeMuLawDecode(byte(i))
		alawDecodeTable[i] = computeALawDecode(byte(i))
	}
	initResampleFilters()
}

func computeMuLawDecode(b byte) int16 {
	u := ^b
	sign := u & 0x80
	exp := (u >> 4) & 0x07
	mant := u & 0x0F
	t := (((int(mant) << 3) + mulawBias) << exp) - mulawBias
	if sign != 0 {
		return int16(-t)
	}
	return int16(t)
}

func computeALawDecode(b byte) int16 {
	a := b ^ 0x55
	sign := a & 0x80
	exp := (a & 0x70) >> 4
	mant := a & 0x0F
	var t int
	if exp == 0 {
		t = (int(mant) << 4) + 8
	} else {
		t = ((int(mant) << 4) + 0x108) << (exp - 1)
	}
	if sign != 0 {
		return int16(t)
	}
	return int16(-t)
}

func initResampleFilters() {
	// 21-tap Blackman-windowed sinc low-pass FIR for 16 kHz -> 8 kHz decimation.
	// Cutoff at 3520 Hz (0.22 * 16000) preserves the 300-3400 Hz telephony voice band
	// while strongly attenuating frequencies above the 4 kHz Nyquist limit.
	const fc = 0.22
	mid := float64(downsampleTaps-1) / 2.0
	var sum float64
	for i := 0; i < downsampleTaps; i++ {
		n := float64(i) - mid
		var h float64
		if n == 0 {
			h = 2.0 * fc
		} else {
			h = math.Sin(2.0*math.Pi*fc*n) / (math.Pi * n)
		}
		w := 0.42 - 0.5*math.Cos(2.0*math.Pi*float64(i)/float64(downsampleTaps-1)) +
			0.08*math.Cos(4.0*math.Pi*float64(i)/float64(downsampleTaps-1))
		downsampleCoeffs[i] = h * w
		sum += downsampleCoeffs[i]
	}
	for i := range downsampleCoeffs {
		downsampleCoeffs[i] /= sum
	}

	// 8-tap windowed-sinc half-sample interpolator for 8 kHz -> 16 kHz polyphase upsampling.
	// Evaluated at offsets d = -3.5, -2.5, -1.5, -0.5, +0.5, +1.5, +2.5, +3.5.
	var usum float64
	center := float64(upsampleTaps-1) / 2.0 // 3.5
	for i := 0; i < upsampleTaps; i++ {
		d := float64(i) - center
		h := math.Sin(math.Pi*d) / (math.Pi * d)
		// Blackman window over [0, upsampleTaps-1]
		w := 0.42 - 0.5*math.Cos(2.0*math.Pi*float64(i+1)/float64(upsampleTaps+1)) +
			0.08*math.Cos(4.0*math.Pi*float64(i+1)/float64(upsampleTaps+1))
		upsampleCoeffs[i] = h * w
		usum += upsampleCoeffs[i]
	}
	for i := range upsampleCoeffs {
		upsampleCoeffs[i] /= usum
	}
}

// DecodeMuLawSample decodes a single ITU-T G.711 μ-law (PCMU) byte to linear PCM16.
func DecodeMuLawSample(b byte) int16 {
	return mulawDecodeTable[b]
}

// EncodeMuLawSample encodes a single linear PCM16 sample to ITU-T G.711 μ-law (PCMU).
func EncodeMuLawSample(s int16) byte {
	var sign int
	mag := int(s)
	if mag < 0 {
		sign = 0x80
		mag = -mag
	}
	if mag > mulawClip {
		mag = mulawClip
	}
	mag += mulawBias

	exp := 7
	for mask := 0x4000; (mag&mask) == 0 && exp > 0; exp, mask = exp-1, mask>>1 {
	}
	mant := (mag >> (exp + 3)) & 0x0F
	return ^byte(sign | (exp << 4) | mant)
}

// DecodeMuLaw decodes a slice of G.711 μ-law bytes into linear PCM16 samples.
func DecodeMuLaw(src []byte) []int16 {
	if len(src) == 0 {
		return nil
	}
	dst := make([]int16, len(src))
	DecodeMuLawInto(dst, src)
	return dst
}

// DecodeMuLawInto decodes μ-law bytes from src into dst and returns the number
// of samples written (min(len(dst), len(src))).
func DecodeMuLawInto(dst []int16, src []byte) int {
	n := len(src)
	if len(dst) < n {
		n = len(dst)
	}
	for i := 0; i < n; i++ {
		dst[i] = mulawDecodeTable[src[i]]
	}
	return n
}

// EncodeMuLaw encodes linear PCM16 samples into G.711 μ-law bytes.
func EncodeMuLaw(src []int16) []byte {
	if len(src) == 0 {
		return nil
	}
	dst := make([]byte, len(src))
	EncodeMuLawInto(dst, src)
	return dst
}

// EncodeMuLawInto encodes PCM16 samples from src into dst as μ-law bytes and
// returns the number of bytes written (min(len(dst), len(src))).
func EncodeMuLawInto(dst []byte, src []int16) int {
	n := len(src)
	if len(dst) < n {
		n = len(dst)
	}
	for i := 0; i < n; i++ {
		dst[i] = EncodeMuLawSample(src[i])
	}
	return n
}

// DecodeALawSample decodes a single ITU-T G.711 A-law (PCMA) byte to linear PCM16.
func DecodeALawSample(b byte) int16 {
	return alawDecodeTable[b]
}

// EncodeALawSample encodes a single linear PCM16 sample to ITU-T G.711 A-law (PCMA).
func EncodeALawSample(s int16) byte {
	var sign int
	mag := int(s)
	if mag >= 0 {
		sign = 0x80
	} else {
		mag = -mag
	}
	if mag > 32767 {
		mag = 32767
	}

	var exp, mant int
	if mag >= 256 {
		exp = 7
		for mask := 0x4000; (mag&mask) == 0 && exp > 1; exp, mask = exp-1, mask>>1 {
		}
		mant = (mag >> (exp + 3)) & 0x0F
	} else {
		exp = 0
		mant = (mag >> 4) & 0x0F
	}
	return byte(sign|(exp<<4)|mant) ^ 0x55
}

// DecodeALaw decodes a slice of G.711 A-law bytes into linear PCM16 samples.
func DecodeALaw(src []byte) []int16 {
	if len(src) == 0 {
		return nil
	}
	dst := make([]int16, len(src))
	DecodeALawInto(dst, src)
	return dst
}

// DecodeALawInto decodes A-law bytes from src into dst and returns the number
// of samples written (min(len(dst), len(src))).
func DecodeALawInto(dst []int16, src []byte) int {
	n := len(src)
	if len(dst) < n {
		n = len(dst)
	}
	for i := 0; i < n; i++ {
		dst[i] = alawDecodeTable[src[i]]
	}
	return n
}

// EncodeALaw encodes linear PCM16 samples into G.711 A-law bytes.
func EncodeALaw(src []int16) []byte {
	if len(src) == 0 {
		return nil
	}
	dst := make([]byte, len(src))
	EncodeALawInto(dst, src)
	return dst
}

// EncodeALawInto encodes PCM16 samples from src into dst as A-law bytes and
// returns the number of bytes written (min(len(dst), len(src))).
func EncodeALawInto(dst []byte, src []int16) int {
	n := len(src)
	if len(dst) < n {
		n = len(dst)
	}
	for i := 0; i < n; i++ {
		dst[i] = EncodeALawSample(src[i])
	}
	return n
}

// Upsampler8To16 is a stateful streaming 8 kHz -> 16 kHz polyphase FIR upsampler.
// It maintains filter state across frames to avoid boundary clicks.
type Upsampler8To16 struct {
	hist [upsampleTaps]float64
}

// NewUpsampler8To16 creates a zero-initialized streaming 8 kHz -> 16 kHz upsampler.
func NewUpsampler8To16() *Upsampler8To16 {
	return &Upsampler8To16{}
}

// Reset clears the internal filter delay line.
func (u *Upsampler8To16) Reset() {
	u.hist = [upsampleTaps]float64{}
}

// Process upsamples 8 kHz PCM16 samples to 16 kHz PCM16 (always returning 2*len(in) samples).
func (u *Upsampler8To16) Process(in []int16) []int16 {
	if len(in) == 0 {
		return nil
	}
	out := make([]int16, len(in)*2)
	u.ProcessInto(out, in)
	return out
}

// ProcessInto writes upsampled 16 kHz PCM16 samples into dst (length >= 2*len(in))
// and returns the number of output samples written.
func (u *Upsampler8To16) ProcessInto(dst, in []int16) int {
	n := len(in)
	if len(dst)/2 < n {
		n = len(dst) / 2
	}
	const midIdx = upsampleTaps/2 - 1 // 3
	for i := 0; i < n; i++ {
		copy(u.hist[:upsampleTaps-1], u.hist[1:])
		u.hist[upsampleTaps-1] = float64(in[i])

		// Phase 0: exact delayed sample at integer index midIdx.
		out0 := u.hist[midIdx]
		// Phase 1: windowed-sinc interpolation at midIdx + 0.5.
		var out1 float64
		for k := 0; k < upsampleTaps; k++ {
			out1 += u.hist[k] * upsampleCoeffs[k]
		}
		dst[2*i] = clampInt16(out0)
		dst[2*i+1] = clampInt16(out1)
	}
	return n * 2
}

// Downsampler16To8 is a stateful streaming 16 kHz -> 8 kHz downsampler with a
// 21-tap Blackman-windowed sinc anti-aliasing low-pass FIR filter.
type Downsampler16To8 struct {
	hist  [downsampleTaps]float64
	phase bool // true when one sample is waiting for its pair
}

// NewDownsampler16To8 creates a zero-initialized streaming 16 kHz -> 8 kHz downsampler.
func NewDownsampler16To8() *Downsampler16To8 {
	return &Downsampler16To8{}
}

// Reset clears the internal filter delay line and decimation phase.
func (d *Downsampler16To8) Reset() {
	d.hist = [downsampleTaps]float64{}
	d.phase = false
}

// Process downsamples 16 kHz PCM16 samples to 8 kHz PCM16 with anti-aliasing.
func (d *Downsampler16To8) Process(in []int16) []int16 {
	if len(in) == 0 {
		return nil
	}
	capOut := (len(in) + 1) / 2
	out := make([]int16, 0, capOut)
	for _, s := range in {
		copy(d.hist[:downsampleTaps-1], d.hist[1:])
		d.hist[downsampleTaps-1] = float64(s)
		if d.phase {
			d.phase = false
			continue
		}
		d.phase = true
		var acc float64
		for k := 0; k < downsampleTaps; k++ {
			acc += d.hist[k] * downsampleCoeffs[k]
		}
		out = append(out, clampInt16(acc))
	}
	return out
}

// Upsample8To16 is a stateless convenience wrapper that upsamples an 8 kHz PCM16
// slice to 16 kHz PCM16.
func Upsample8To16(in []int16) []int16 {
	return NewUpsampler8To16().Process(in)
}

// Downsample16To8 is a stateless convenience wrapper that downsamples a 16 kHz PCM16
// slice to 8 kHz PCM16 using an anti-aliasing low-pass filter.
func Downsample16To8(in []int16) []int16 {
	return NewDownsampler16To8().Process(in)
}

func clampInt16(v float64) int16 {
	r := math.Round(v)
	if r > 32767 {
		return 32767
	}
	if r < -32768 {
		return -32768
	}
	return int16(r)
}
