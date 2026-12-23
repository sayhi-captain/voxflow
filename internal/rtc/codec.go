// Package rtc implements the Pion WebRTC + Opus full-duplex media transport
// for voxflow (Phase 2 Slice 2.4).
package rtc

import (
	"fmt"
	"math"
	"sync"
)

const (
	// InternalSampleRate is voxflow's canonical 16 kHz mono PCM16 rate.
	InternalSampleRate = 16000
	// FrameSamples20ms is one 20 ms frame at 16 kHz (320 samples).
	FrameSamples20ms = 320
)

// AudioCodec encodes/decodes 20 ms 16 kHz mono PCM16 frames to/from RTP payloads.
type AudioCodec interface {
	MimeType() string
	ClockRate() uint32
	Channels() uint16
	// Encode encodes one 20 ms 16 kHz mono PCM16 frame (320 samples) into dst.
	Encode(pcm16k []int16, dst []byte) (int, error)
	// Decode decodes one RTP payload into 16 kHz mono PCM16 samples in dst.
	Decode(payload []byte, dst []int16) (int, error)
	Close()
}

// GainFader applies smooth sample-level ducking, resuming, and click-free
// 10 ms fade-out on outbound 16 kHz PCM frames before Opus/PCMU encoding.
type GainFader struct {
	mu          sync.Mutex
	gain        float64
	targetGain  float64
	step        float64
	remaining   int
	flushing    bool
	muted       bool
	activeGenID uint64
}

// NewGainFader creates a unity-gain fader.
func NewGainFader() *GainFader {
	return &GainFader{gain: 1.0, targetGain: 1.0}
}

// SetGen activates a new agent generation at unity gain.
func (f *GainFader) SetGen(genID uint64) {
	f.mu.Lock()
	defer f.mu.Unlock()
	if genID == 0 || genID == f.activeGenID {
		return
	}
	f.activeGenID = genID
	f.gain = 1.0
	f.targetGain = 1.0
	f.step = 0
	f.remaining = 0
	f.flushing = false
	f.muted = false
}

// Duck ramps gain smoothly down to targetGain over rampMs.
func (f *GainFader) Duck(genID uint64, targetGain float64, rampMs int) {
	f.mu.Lock()
	defer f.mu.Unlock()
	if genID > 0 && f.activeGenID > 0 && genID < f.activeGenID {
		return
	}
	if targetGain < 0 {
		targetGain = 0
	}
	if targetGain > 1 {
		targetGain = 1
	}
	if rampMs <= 0 {
		rampMs = 20
	}
	f.flushing = false
	f.muted = false
	f.startRampLocked(targetGain, rampMs)
}

// Resume ramps gain smoothly back to 1.0 over rampMs.
func (f *GainFader) Resume(genID uint64, rampMs int) {
	f.mu.Lock()
	defer f.mu.Unlock()
	if genID > 0 && f.activeGenID > 0 && genID < f.activeGenID {
		return
	}
	if rampMs <= 0 {
		rampMs = 20
	}
	f.flushing = false
	f.muted = false
	f.startRampLocked(1.0, rampMs)
}

// Flush ramps gain linearly to 0.0 over fadeOutMs and then mutes until SetGen.
func (f *GainFader) Flush(genID uint64, fadeOutMs int) {
	f.mu.Lock()
	defer f.mu.Unlock()
	if genID > 0 && f.activeGenID > 0 && genID < f.activeGenID {
		return
	}
	if fadeOutMs <= 0 {
		fadeOutMs = 10
	}
	f.flushing = true
	f.startRampLocked(0.0, fadeOutMs)
}

func (f *GainFader) startRampLocked(target float64, ms int) {
	samples := int(math.Round(float64(InternalSampleRate*ms) / 1000.0))
	if samples < 1 {
		samples = 1
	}
	f.targetGain = target
	f.step = (target - f.gain) / float64(samples)
	f.remaining = samples
}

// Process writes the gain-adjusted frame into dst. Returns false when the
// current generation has finished fading out and subsequent stale frames
// should be suppressed.
func (f *GainFader) Process(src, dst []int16) bool {
	f.mu.Lock()
	defer f.mu.Unlock()
	if f.muted {
		return false
	}
	n := len(src)
	if len(dst) < n {
		n = len(dst)
	}
	for i := 0; i < n; i++ {
		if f.remaining > 0 {
			f.gain += f.step
			f.remaining--
			if f.remaining == 0 {
				f.gain = f.targetGain
				if f.flushing {
					f.muted = true
					f.flushing = false
				}
			}
		}
		if f.muted {
			dst[i] = 0
			continue
		}
		v := math.Round(float64(src[i]) * f.gain)
		if v > 32767 {
			v = 32767
		} else if v < -32768 {
			v = -32768
		}
		dst[i] = int16(v)
	}
	return true
}

// ---- G.711 u-law (PCMU) zero-CGO fallback codec ----------------------------

// PCMUCodec implements 8 kHz G.711 u-law with 16 kHz <-> 8 kHz resampling so
// CGO_ENABLED=0 builds and tests work without libopus.
type PCMUCodec struct {
	prevSample int16
}

// NewPCMUCodec returns a zero-dependency G.711 u-law codec.
func NewPCMUCodec() *PCMUCodec { return &PCMUCodec{} }

// MimeType implements AudioCodec.
func (*PCMUCodec) MimeType() string { return "audio/PCMU" }

// ClockRate implements AudioCodec.
func (*PCMUCodec) ClockRate() uint32 { return 8000 }

// Channels implements AudioCodec.
func (*PCMUCodec) Channels() uint16 { return 1 }

// Close implements AudioCodec.
func (*PCMUCodec) Close() {}

// Encode implements AudioCodec.
func (*PCMUCodec) Encode(pcm16k []int16, dst []byte) (int, error) {
	nOut := len(pcm16k) / 2
	if len(dst) < nOut {
		return 0, fmt.Errorf("pcmu: dst buffer too small (%d < %d)", len(dst), nOut)
	}
	for i := 0; i < nOut; i++ {
		avg := (int32(pcm16k[2*i]) + int32(pcm16k[2*i+1])) / 2
		dst[i] = linearToULaw(int16(avg))
	}
	return nOut, nil
}

// Decode implements AudioCodec.
func (c *PCMUCodec) Decode(payload []byte, dst []int16) (int, error) {
	nOut := len(payload) * 2
	if len(dst) < nOut {
		return 0, fmt.Errorf("pcmu: dst buffer too small (%d < %d)", len(dst), nOut)
	}
	prev := int32(c.prevSample)
	for i, b := range payload {
		cur := int32(ulawToLinear(b))
		dst[2*i] = int16((prev + cur) / 2)
		dst[2*i+1] = int16(cur)
		prev = cur
	}
	c.prevSample = int16(prev)
	return nOut, nil
}

func linearToULaw(sample int16) byte {
	const (
		bias = 0x84
		clip = 32635
	)
	sign := byte(0)
	pcm := int(sample)
	if pcm < 0 {
		sign = 0x80
		pcm = -pcm
	}
	if pcm > clip {
		pcm = clip
	}
	pcm += bias
	exp := byte(7)
	for expMask := 0x4000; (pcm&expMask) == 0 && exp > 0; exp-- {
		expMask >>= 1
	}
	mantissa := byte((pcm >> (exp + 3)) & 0x0f)
	return ^(sign | (exp << 4) | mantissa)
}

func ulawToLinear(u byte) int16 {
	u = ^u
	sign := u & 0x80
	exp := (u >> 4) & 0x07
	mantissa := u & 0x0f
	sample := ((int(mantissa) << 3) + 0x84) << exp
	sample -= 0x84
	if sign != 0 {
		return int16(-sample)
	}
	return int16(sample)
}
