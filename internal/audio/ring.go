package audio

import "errors"

// ErrExpired is returned when a requested window has been overwritten.
var ErrExpired = errors.New("audio: window no longer in ring")

// ErrFuture is returned when a requested window has not been written yet.
var ErrFuture = errors.New("audio: window not yet written")

// Ring is the raw-branch ring buffer (design 4.1 item 5). It stores the most
// recent `capacity` contiguous samples and is addressed by pts. It is not safe
// for concurrent use; each session owns one.
type Ring struct {
	buf     []int16
	basePts int64 // pts of the first sample ever written
	written int64 // total samples written since basePts
}

// NewRing returns a ring of the given capacity whose first sample will have
// timestamp startPts.
func NewRing(capacity int, startPts int64) *Ring {
	if capacity <= 0 {
		panic("audio: ring capacity must be positive")
	}
	return &Ring{buf: make([]int16, capacity), basePts: startPts}
}

// Write appends contiguous samples. It never allocates.
func (r *Ring) Write(pcm []int16) {
	c := len(r.buf)
	if len(pcm) >= c {
		skipped := len(pcm) - c
		r.written += int64(skipped)
		pcm = pcm[skipped:]
	}
	pos := int(r.written % int64(c))
	n := copy(r.buf[pos:], pcm)
	if n < len(pcm) {
		copy(r.buf, pcm[n:])
	}
	r.written += int64(len(pcm))
}

// EndPts is the pts one past the newest sample.
func (r *Ring) EndPts() int64 { return r.basePts + r.written }

// StartPts is the pts of the oldest sample still held.
func (r *Ring) StartPts() int64 {
	oldest := r.written - int64(len(r.buf))
	if oldest < 0 {
		oldest = 0
	}
	return r.basePts + oldest
}

// Len is the number of samples currently held.
func (r *Ring) Len() int { return int(r.EndPts() - r.StartPts()) }

// ReadFrom copies samples beginning at pts into dst and returns how many were
// copied (up to len(dst) or the newest sample).
func (r *Ring) ReadFrom(pts int64, dst []int16) (int, error) {
	if pts < r.StartPts() {
		return 0, ErrExpired
	}
	end := r.EndPts()
	if pts > end {
		return 0, ErrFuture
	}
	n := int(end - pts)
	if n > len(dst) {
		n = len(dst)
	}
	c := len(r.buf)
	pos := int((pts - r.basePts) % int64(c))
	k := copy(dst[:n], r.buf[pos:])
	if k < n {
		copy(dst[k:n], r.buf)
	}
	return n, nil
}

// ReadLast copies up to len(dst) of the newest samples (oldest first) and
// returns the count and the pts of the first copied sample.
func (r *Ring) ReadLast(dst []int16) (n int, firstPts int64) {
	n = len(dst)
	if l := r.Len(); n > l {
		n = l
	}
	firstPts = r.EndPts() - int64(n)
	if n > 0 {
		_, _ = r.ReadFrom(firstPts, dst[:n])
	}
	return n, firstPts
}
