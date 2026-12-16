package telemetry

import (
	"math"
	"sort"
	"sync/atomic"
)

// Percentile returns the q-quantile (0..1) of xs using the nearest-rank
// method. It does not modify xs. Empty input yields NaN.
func Percentile(xs []float64, q float64) float64 {
	if len(xs) == 0 {
		return math.NaN()
	}
	s := append([]float64(nil), xs...)
	sort.Float64s(s)
	if q <= 0 {
		return s[0]
	}
	if q >= 1 {
		return s[len(s)-1]
	}
	idx := int(math.Ceil(q*float64(len(s)))) - 1
	if idx < 0 {
		idx = 0
	}
	return s[idx]
}

// Histogram is a fixed-width, lock-free histogram for hot-path latency
// observations (tick lateness etc.). Values >= width*len(buckets) land in the
// last bucket; negative values clamp to 0.
type Histogram struct {
	width   float64
	buckets []atomic.Uint64
	count   atomic.Uint64
	max     atomic.Uint64 // float64 bits of the largest observation
}

// NewHistogram returns a histogram of n buckets each `width` wide.
func NewHistogram(width float64, n int) *Histogram {
	return &Histogram{width: width, buckets: make([]atomic.Uint64, n)}
}

// Observe records v. It never allocates.
func (h *Histogram) Observe(v float64) {
	if v < 0 {
		v = 0
	}
	i := int(v / h.width)
	if i >= len(h.buckets) {
		i = len(h.buckets) - 1
	}
	h.buckets[i].Add(1)
	h.count.Add(1)
	for {
		cur := h.max.Load()
		if v <= math.Float64frombits(cur) || h.max.CompareAndSwap(cur, math.Float64bits(v)) {
			return
		}
	}
}

// Count is the number of observations.
func (h *Histogram) Count() uint64 { return h.count.Load() }

// Max is the largest observed value.
func (h *Histogram) Max() float64 { return math.Float64frombits(h.max.Load()) }

// Quantile returns the upper edge of the bucket containing the q-quantile.
// Empty histograms return 0.
func (h *Histogram) Quantile(q float64) float64 {
	total := h.count.Load()
	if total == 0 {
		return 0
	}
	target := uint64(math.Ceil(q * float64(total)))
	if target < 1 {
		target = 1
	}
	var cum uint64
	for i := range h.buckets {
		cum += h.buckets[i].Load()
		if cum >= target {
			return float64(i+1) * h.width
		}
	}
	return float64(len(h.buckets)) * h.width
}
