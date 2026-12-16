package vad

import "math"

// EnergyModel is the pure-Go fallback VAD (design 4.2): block RMS in dBFS
// mapped through a sigmoid to a pseudo-probability, with a zero-crossing
// attenuation for hiss-like blocks (high ZCR at low level).
//
// With CenterDB=-40 the default pos/neg thresholds (0.5/0.35) correspond to
// about -40 dBFS / -41.9 dBFS. It is stateless, so Release is a no-op.
type EnergyModel struct {
	CenterDB float64
	SlopeDB  float64
}

// NewEnergyModel returns a model with the given sigmoid centre and slope.
func NewEnergyModel(centerDB, slopeDB float64) *EnergyModel {
	return &EnergyModel{CenterDB: centerDB, SlopeDB: slopeDB}
}

const (
	hissZCR    = 0.45  // zero-crossing rate above which a quiet block looks like hiss
	hissLevel  = -30.0 // dBFS below which the ZCR attenuation applies
	hissFactor = 0.5
)

// Probs implements Model.
func (m *EnergyModel) Probs(batch []Block, out []float32) {
	for i := range batch {
		out[i] = m.blockProb(batch[i].Samples)
	}
}

// Release implements Model.
func (m *EnergyModel) Release(uint32) {}

func (m *EnergyModel) blockProb(s []int16) float32 {
	if len(s) == 0 {
		return 0
	}
	var sum float64
	crossings := 0
	prev := s[0]
	for _, v := range s {
		f := float64(v)
		sum += f * f
		if (v >= 0) != (prev >= 0) {
			crossings++
		}
		prev = v
	}
	rms := math.Sqrt(sum / float64(len(s)))
	db := -120.0
	if rms > 0 {
		db = 20 * math.Log10(rms/32768)
	}
	p := 1 / (1 + math.Exp(-(db-m.CenterDB)/m.SlopeDB))
	if db < hissLevel && float64(crossings)/float64(len(s)) > hissZCR {
		p *= hissFactor
	}
	return float32(p)
}
