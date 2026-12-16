package audio

import (
	"bytes"
	"errors"
	"reflect"
	"testing"
)

func ramp(n int, from int16) []int16 {
	s := make([]int16, n)
	for i := range s {
		s[i] = from + int16(i)
	}
	return s
}

func TestReframerAcrossPacketSizes(t *testing.T) {
	for _, pkt := range []int{160, 320, 640, 960, 1000, 7} {
		r := NewReframer(VADBlock)
		src := ramp(VADBlock*10, 0)
		var starts []int64
		var all []int16
		emit := func(pts int64, b []int16) {
			starts = append(starts, pts)
			all = append(all, b...)
		}
		for off := 0; off < len(src); off += pkt {
			end := off + pkt
			if end > len(src) {
				end = len(src)
			}
			if err := r.Push(int64(off), src[off:end], emit); err != nil {
				t.Fatalf("pkt=%d: %v", pkt, err)
			}
		}
		if len(starts) != 10 {
			t.Fatalf("pkt=%d: blocks=%d want 10", pkt, len(starts))
		}
		for i, s := range starts {
			if s != int64(i*VADBlock) {
				t.Fatalf("pkt=%d: block %d pts=%d", pkt, i, s)
			}
		}
		if !reflect.DeepEqual(all, src) {
			t.Fatalf("pkt=%d: reframed audio differs from source", pkt)
		}
	}
}

func TestReframerDiscontinuityReanchors(t *testing.T) {
	r := NewReframer(4)
	var starts []int64
	emit := func(pts int64, _ []int16) { starts = append(starts, pts) }
	if err := r.Push(0, make([]int16, 6), emit); err != nil { // 1 block + 2 buffered
		t.Fatal(err)
	}
	err := r.Push(100, make([]int16, 4), emit) // gap: partial dropped
	if !errors.Is(err, ErrDiscontinuity) {
		t.Fatalf("err = %v, want ErrDiscontinuity", err)
	}
	if r.Discontinuities != 1 {
		t.Fatalf("Discontinuities = %d", r.Discontinuities)
	}
	if !reflect.DeepEqual(starts, []int64{0, 100}) {
		t.Fatalf("starts = %v", starts)
	}
}

func TestRingWrapAndRead(t *testing.T) {
	r := NewRing(8, 1000)
	r.Write(ramp(5, 0))
	if r.StartPts() != 1000 || r.EndPts() != 1005 || r.Len() != 5 {
		t.Fatalf("start=%d end=%d len=%d", r.StartPts(), r.EndPts(), r.Len())
	}
	r.Write(ramp(6, 5)) // total 11 > cap 8: oldest 3 overwritten
	if r.StartPts() != 1003 || r.EndPts() != 1011 {
		t.Fatalf("start=%d end=%d", r.StartPts(), r.EndPts())
	}
	dst := make([]int16, 8)
	n, err := r.ReadFrom(1003, dst)
	if err != nil || n != 8 {
		t.Fatalf("n=%d err=%v", n, err)
	}
	if !reflect.DeepEqual(dst, ramp(8, 3)) {
		t.Fatalf("dst = %v", dst)
	}
	if _, err := r.ReadFrom(1002, dst); !errors.Is(err, ErrExpired) {
		t.Fatalf("err = %v, want ErrExpired", err)
	}
	if _, err := r.ReadFrom(1012, dst); !errors.Is(err, ErrFuture) {
		t.Fatalf("err = %v, want ErrFuture", err)
	}
	last := make([]int16, 3)
	n, first := r.ReadLast(last)
	if n != 3 || first != 1008 || !reflect.DeepEqual(last, ramp(3, 8)) {
		t.Fatalf("ReadLast n=%d first=%d last=%v", n, first, last)
	}
}

func TestRingOversizedWrite(t *testing.T) {
	r := NewRing(4, 0)
	r.Write(ramp(10, 0))
	if r.StartPts() != 6 || r.EndPts() != 10 {
		t.Fatalf("start=%d end=%d", r.StartPts(), r.EndPts())
	}
	dst := make([]int16, 4)
	if _, err := r.ReadFrom(6, dst); err != nil || !reflect.DeepEqual(dst, ramp(4, 6)) {
		t.Fatalf("dst=%v err=%v", dst, err)
	}
}

func TestWAVRoundTrip(t *testing.T) {
	src := ramp(1000, -500)
	var buf bytes.Buffer
	if err := WriteWAV(&buf, src, 16000); err != nil {
		t.Fatal(err)
	}
	got, rate, err := ReadWAV(&buf)
	if err != nil || rate != 16000 || !reflect.DeepEqual(got, src) {
		t.Fatalf("rate=%d err=%v equal=%v", rate, err, reflect.DeepEqual(got, src))
	}
}

func TestReadWAVRejectsGarbage(t *testing.T) {
	if _, _, err := ReadWAV(bytes.NewReader([]byte("not a wav file at all"))); err == nil {
		t.Fatal("expected error")
	}
}

func TestBufPool(t *testing.T) {
	p := NewBufPool(VADBlock)
	b := p.Get()
	if len(*b) != VADBlock {
		t.Fatalf("len = %d", len(*b))
	}
	p.Put(b)
	wrong := make([]int16, 3)
	p.Put(&wrong) // ignored, must not panic or poison the pool
	if got := p.Get(); len(*got) != VADBlock {
		t.Fatalf("pool returned len %d", len(*got))
	}
}

// Zero-allocation guards (design 4.1 item 9): re-framer and ring hot paths.

func TestReframerAllocs(t *testing.T) {
	r := NewReframer(VADBlock)
	pkt := make([]int16, Frame20ms)
	var pts int64
	sink := 0
	emit := func(_ int64, b []int16) { sink += len(b) }
	for i := 0; i < 64; i++ { // warm up
		_ = r.Push(pts, pkt, emit)
		pts += int64(len(pkt))
	}
	allocs := testing.AllocsPerRun(1000, func() {
		_ = r.Push(pts, pkt, emit)
		pts += int64(len(pkt))
	})
	if allocs != 0 {
		t.Fatalf("Reframer.Push allocs/op = %v, want 0", allocs)
	}
}

func TestRingAllocs(t *testing.T) {
	r := NewRing(RawRingSamples, 0)
	blk := make([]int16, VADBlock)
	dst := make([]int16, 8*SampleRate)
	allocs := testing.AllocsPerRun(1000, func() {
		r.Write(blk)
		_, _ = r.ReadLast(dst[:VADBlock])
	})
	if allocs != 0 {
		t.Fatalf("Ring write+read allocs/op = %v, want 0", allocs)
	}
}

func BenchmarkReframerPush(b *testing.B) {
	r := NewReframer(VADBlock)
	pkt := make([]int16, Frame20ms)
	var pts int64
	emit := func(int64, []int16) {}
	b.ReportAllocs()
	for i := 0; i < b.N; i++ {
		_ = r.Push(pts, pkt, emit)
		pts += int64(len(pkt))
	}
}

func BenchmarkRingWrite(b *testing.B) {
	r := NewRing(RawRingSamples, 0)
	blk := make([]int16, VADBlock)
	b.ReportAllocs()
	for i := 0; i < b.N; i++ {
		r.Write(blk)
	}
}
