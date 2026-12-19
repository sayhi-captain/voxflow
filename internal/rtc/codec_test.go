package rtc

import (
	"math"
	"testing"
)

func TestDefaultCodecRoundTrip20ms(t *testing.T) {
	codec, err := NewDefaultCodec()
	if err != nil {
		t.Fatalf("NewDefaultCodec: %v", err)
	}
	defer codec.Close()

	// Generate a 440 Hz sine wave for one 20 ms frame (320 samples @ 16 kHz).
	in := make([]int16, FrameSamples20ms)
	for i := range in {
		in[i] = int16(12000 * math.Sin(2*math.Pi*440*float64(i)/float64(InternalSampleRate)))
	}
	pkt := make([]byte, 1500)
	n, err := codec.Encode(in, pkt)
	if err != nil || n == 0 {
		t.Fatalf("Encode(%s): n=%d err=%v", codec.MimeType(), n, err)
	}
	out := make([]int16, FrameSamples20ms*2)
	decN, err := codec.Decode(pkt[:n], out)
	if err != nil || decN != FrameSamples20ms {
		t.Fatalf("Decode(%s): decN=%d (want %d) err=%v", codec.MimeType(), decN, FrameSamples20ms, err)
	}
	var energy float64
	for i := 0; i < decN; i++ {
		v := float64(out[i]) / 32768.0
		energy += v * v
	}
	if energy == 0 {
		t.Fatalf("Decode(%s) produced silence", codec.MimeType())
	}
}

func TestGainFaderDuckResumeAndFlush(t *testing.T) {
	f := NewGainFader()
	f.SetGen(1)

	src := make([]int16, FrameSamples20ms)
	for i := range src {
		src[i] = 10000
	}
	dst := make([]int16, FrameSamples20ms)

	// Duck to 0.02 over 20 ms (320 samples): last sample should be ~200.
	f.Duck(1, 0.02, 20)
	if !f.Process(src, dst) {
		t.Fatal("expected frame to be emitted during duck")
	}
	if dst[len(dst)-1] > 250 || dst[len(dst)-1] < 150 {
		t.Fatalf("unexpected ducked tail sample: %d (want ~200)", dst[len(dst)-1])
	}

	// Resume back to 1.0 over 20 ms: last sample should return near 10000.
	f.Resume(1, 20)
	if !f.Process(src, dst) {
		t.Fatal("expected frame to be emitted during resume")
	}
	if dst[len(dst)-1] < 9900 {
		t.Fatalf("unexpected resumed tail sample: %d (want ~10000)", dst[len(dst)-1])
	}

	// Flush over 10 ms (160 samples): second half of 20 ms frame should be 0,
	// and subsequent frames of gen 1 should be suppressed.
	f.Flush(1, 10)
	if !f.Process(src, dst) {
		t.Fatal("expected fade-out frame to be emitted")
	}
	if dst[len(dst)-1] != 0 {
		t.Fatalf("expected 0 after 10 ms fade-out, got %d", dst[len(dst)-1])
	}
	if f.Process(src, dst) {
		t.Fatal("expected stale frame after flush to be suppressed")
	}

	// New generation resets unity gain.
	f.SetGen(2)
	if !f.Process(src, dst) || dst[0] != 10000 {
		t.Fatalf("expected unity gain on gen 2, got %d", dst[0])
	}
}
