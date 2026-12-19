package audio

import (
	"math"
	"testing"
)

func genSine(freqHz, sampleRate float64, n int, amp float64) []int16 {
	out := make([]int16, n)
	for i := 0; i < n; i++ {
		out[i] = clampInt16(amp * math.Sin(2.0*math.Pi*freqHz*float64(i)/sampleRate))
	}
	return out
}

func calcSNRDB(ref, test []int16) float64 {
	var sigPow, errPow float64
	n := len(ref)
	if len(test) < n {
		n = len(test)
	}
	for i := 0; i < n; i++ {
		r := float64(ref[i])
		e := r - float64(test[i])
		sigPow += r * r
		errPow += e * e
	}
	if errPow == 0 {
		return math.Inf(1)
	}
	return 10.0 * math.Log10(sigPow/errPow)
}

func rms(xs []int16) float64 {
	if len(xs) == 0 {
		return 0
	}
	var sum float64
	for _, x := range xs {
		v := float64(x)
		sum += v * v
	}
	return math.Sqrt(sum / float64(len(xs)))
}

func TestMuLawCodecVectorsAndSNR(t *testing.T) {
	// Standard G.711 μ-law silence bytes decode to 0.
	if got := DecodeMuLawSample(0xFF); got != 0 {
		t.Fatalf("DecodeMuLawSample(0xFF) = %d, want 0", got)
	}
	if got := DecodeMuLawSample(0x7F); got != 0 {
		t.Fatalf("DecodeMuLawSample(0x7F) = %d, want 0", got)
	}
	if got := EncodeMuLawSample(0); got != 0xFF {
		t.Fatalf("EncodeMuLawSample(0) = 0x%02X, want 0xFF", got)
	}
	// Peak positive and negative decode symmetrically.
	posMax := DecodeMuLawSample(0x80)
	negMax := DecodeMuLawSample(0x00)
	if posMax != 32124 || negMax != -32124 {
		t.Fatalf("mu-law peaks = (%d, %d), want (32124, -32124)", posMax, negMax)
	}
	// Extreme int16 (-32768) must not overflow.
	if got := DecodeMuLawSample(EncodeMuLawSample(-32768)); got != -32124 {
		t.Fatalf("mu-law roundtrip(-32768) = %d, want -32124", got)
	}

	// Round-trip SNR on 1 kHz tone at 8 kHz (G.711 typically achieves ~37-38 dB).
	tone := genSine(1000, TelephonySampleRate, 800, 16000)
	decoded := DecodeMuLaw(EncodeMuLaw(tone))
	snr := calcSNRDB(tone, decoded)
	if snr < 34.0 {
		t.Fatalf("mu-law 1kHz round-trip SNR = %.2f dB, want >= 34 dB", snr)
	}
}

func TestALawCodecVectorsAndSNR(t *testing.T) {
	// Positive and negative smallest steps.
	if got := DecodeALawSample(0xD5); got != 8 {
		t.Fatalf("DecodeALawSample(0xD5) = %d, want 8", got)
	}
	if got := DecodeALawSample(0x55); got != -8 {
		t.Fatalf("DecodeALawSample(0x55) = %d, want -8", got)
	}
	if got := EncodeALawSample(0); got != 0xD5 {
		t.Fatalf("EncodeALawSample(0) = 0x%02X, want 0xD5", got)
	}
	// Extreme int16 (-32768) must not overflow.
	if got := DecodeALawSample(EncodeALawSample(-32768)); got != -32256 {
		t.Fatalf("a-law roundtrip(-32768) = %d, want -32256", got)
	}

	// Round-trip SNR on 1 kHz tone at 8 kHz (G.711 A-law typically achieves ~37-38 dB).
	tone := genSine(1000, TelephonySampleRate, 800, 16000)
	decoded := DecodeALaw(EncodeALaw(tone))
	snr := calcSNRDB(tone, decoded)
	if snr < 34.0 {
		t.Fatalf("a-law 1kHz round-trip SNR = %.2f dB, want >= 34 dB", snr)
	}
}

func TestResampleRoundTripSNR(t *testing.T) {
	// Generate 1 kHz sine at 8 kHz, upsample to 16 kHz, downsample back to 8 kHz.
	in8k := genSine(1000, TelephonySampleRate, 800, 16000)
	up16k := Upsample8To16(in8k)
	if len(up16k) != len(in8k)*2 {
		t.Fatalf("len(up16k) = %d, want %d", len(up16k), len(in8k)*2)
	}
	down8k := Downsample16To8(up16k)
	if len(down8k) != len(in8k) {
		t.Fatalf("len(down8k) = %d, want %d", len(down8k), len(in8k))
	}

	// Find best alignment delay in steady-state region (accounting for FIR group delay:
	// upsampler = 4 samples at 8kHz, downsampler = 5 samples at 8kHz -> total ~9 samples).
	const margin = 40
	bestSNR := -100.0
	for delay := 0; delay <= 16; delay++ {
		ref := in8k[margin : len(in8k)-margin-delay]
		got := down8k[margin+delay : len(down8k)-margin]
		snr := calcSNRDB(ref, got)
		if snr > bestSNR {
			bestSNR = snr
		}
	}
	if bestSNR < 40.0 {
		t.Fatalf("8k->16k->8k round-trip SNR = %.2f dB, want >= 40 dB", bestSNR)
	}
}

func TestDownsampleAntiAliasing(t *testing.T) {
	// Passband tone (1 kHz) vs stopband tone (6 kHz, above 4 kHz Nyquist of 8 kHz).
	pass16k := genSine(1000, SampleRate, 1600, 16000)
	stop16k := genSine(6000, SampleRate, 1600, 16000)

	pass8k := Downsample16To8(pass16k)
	stop8k := Downsample16To8(stop16k)

	// Measure RMS in steady state (skip initial filter transient).
	passRMS := rms(pass8k[32:])
	stopRMS := rms(stop8k[32:])
	attenuationDB := 20.0 * math.Log10(passRMS/math.Max(stopRMS, 1e-6))
	if attenuationDB < 35.0 {
		t.Fatalf("anti-aliasing attenuation at 6kHz = %.2f dB (passRMS=%.1f, stopRMS=%.1f), want >= 35 dB",
			attenuationDB, passRMS, stopRMS)
	}
}

func TestStreamingResamplerBitIdenticalToBatch(t *testing.T) {
	// 8 kHz -> 16 kHz chunked in 20 ms (160-sample) frames vs single batch.
	in8k := genSine(750, TelephonySampleRate, 160*10, 14000)
	batchUp := Upsample8To16(in8k)

	u := NewUpsampler8To16()
	var streamUp []int16
	for off := 0; off < len(in8k); off += 160 {
		streamUp = append(streamUp, u.Process(in8k[off:off+160])...)
	}
	if len(streamUp) != len(batchUp) {
		t.Fatalf("streamUp len = %d, want %d", len(streamUp), len(batchUp))
	}
	for i := range batchUp {
		if streamUp[i] != batchUp[i] {
			t.Fatalf("upsample mismatch at sample %d: stream=%d batch=%d", i, streamUp[i], batchUp[i])
		}
	}

	// 16 kHz -> 8 kHz chunked in uneven (including odd-length) frames vs single batch.
	in16k := genSine(750, SampleRate, 320*10, 14000)
	batchDown := Downsample16To8(in16k)

	d := NewDownsampler16To8()
	var streamDown []int16
	chunks := []int{319, 321, 160, 480, 320, 320, 320, 320, 320, 320}
	pos := 0
	for _, sz := range chunks {
		streamDown = append(streamDown, d.Process(in16k[pos:pos+sz])...)
		pos += sz
	}
	if len(streamDown) != len(batchDown) {
		t.Fatalf("streamDown len = %d, want %d", len(streamDown), len(batchDown))
	}
	for i := range batchDown {
		if streamDown[i] != batchDown[i] {
			t.Fatalf("downsample mismatch at sample %d: stream=%d batch=%d", i, streamDown[i], batchDown[i])
		}
	}
}

func TestEmptyInputs(t *testing.T) {
	if got := DecodeMuLaw(nil); got != nil {
		t.Fatalf("DecodeMuLaw(nil) = %v, want nil", got)
	}
	if got := EncodeMuLaw(nil); got != nil {
		t.Fatalf("EncodeMuLaw(nil) = %v, want nil", got)
	}
	if got := DecodeALaw(nil); got != nil {
		t.Fatalf("DecodeALaw(nil) = %v, want nil", got)
	}
	if got := EncodeALaw(nil); got != nil {
		t.Fatalf("EncodeALaw(nil) = %v, want nil", got)
	}
	if got := Upsample8To16(nil); got != nil {
		t.Fatalf("Upsample8To16(nil) = %v, want nil", got)
	}
	if got := Downsample16To8(nil); got != nil {
		t.Fatalf("Downsample16To8(nil) = %v, want nil", got)
	}
}
