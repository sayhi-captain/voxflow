// Package audio holds the data-plane primitives from design section 4.1:
// the re-framer, the raw ring, pooled buffers and WAV IO.
//
// All timestamps are pts_samples at 16 kHz; wall-clock is never used here.
package audio

import "sync"

// Kernel audio framing constants at 16 kHz mono PCM16.
const (
	SampleRate = 16000
	// VADBlock is the Silero-compatible 32 ms block (512 samples).
	VADBlock = 512
	// Frame20ms is the ASR/egress frame (320 samples).
	Frame20ms = 320
	// RawRingSamples is the 16 s raw (un-denoised) ring per session.
	RawRingSamples = 16 * SampleRate
)

// FrameHeader is the compact per-frame header of the data plane (design 3.2).
type FrameHeader struct {
	Session    uint32
	Seq        uint64
	PtsSamples int64
	SampleRate int
}

// BufPool recycles fixed-length PCM buffers so hot paths do not allocate.
type BufPool struct {
	size int
	p    sync.Pool
}

// NewBufPool returns a pool of []int16 buffers of length size.
func NewBufPool(size int) *BufPool {
	bp := &BufPool{size: size}
	bp.p.New = func() any {
		b := make([]int16, size)
		return &b
	}
	return bp
}

// Get returns a buffer of length size. Contents are unspecified.
func (bp *BufPool) Get() *[]int16 { return bp.p.Get().(*[]int16) }

// Put returns a buffer to the pool.
func (bp *BufPool) Put(b *[]int16) {
	if b == nil || len(*b) != bp.size {
		return
	}
	bp.p.Put(b)
}
