package audio

import "errors"

// ErrDiscontinuity is returned by Reframer.Push when a packet's pts does not
// continue the previous one. The packet is still processed (re-anchored) but
// the caller must mark the run `degraded` (design 4.1 item 7).
var ErrDiscontinuity = errors.New("audio: pts discontinuity")

// Reframer converts arbitrary packet sizes (10/20/40/60 ms) into fixed-size
// blocks: 512 samples for VAD, 320 for ASR/egress. It allocates only at
// construction; the block passed to emit is valid only during the callback.
type Reframer struct {
	size   int
	buf    []int16
	n      int   // samples currently buffered
	cursor int64 // pts of the next incoming sample
	start  int64 // pts of buf[0] while n > 0
	seen   bool

	// Discontinuities counts re-anchors caused by non-contiguous packets.
	Discontinuities int
}

// NewReframer returns a re-framer producing blocks of size samples.
func NewReframer(size int) *Reframer {
	if size <= 0 {
		panic("audio: reframer size must be positive")
	}
	return &Reframer{size: size, buf: make([]int16, size)}
}

// Push feeds a packet whose first sample has timestamp pts. emit is called
// once per completed block with the block's first-sample pts.
func (r *Reframer) Push(pts int64, pcm []int16, emit func(pts int64, block []int16)) error {
	var err error
	if !r.seen {
		r.seen = true
		r.cursor = pts
	} else if pts != r.cursor {
		// Gap or overlap: drop the partial block and re-anchor.
		r.n = 0
		r.cursor = pts
		r.Discontinuities++
		err = ErrDiscontinuity
	}
	for len(pcm) > 0 {
		if r.n == 0 {
			r.start = r.cursor
		}
		k := copy(r.buf[r.n:], pcm)
		r.n += k
		r.cursor += int64(k)
		pcm = pcm[k:]
		if r.n == r.size {
			emit(r.start, r.buf)
			r.n = 0
		}
	}
	return err
}

// Buffered returns the number of samples waiting for a full block.
func (r *Reframer) Buffered() int { return r.n }
