package vad

import "math"

// Default hiss-attenuation thresholds for EnergyModel.
const (
	DefaultHissZCR     = 0.45  // zero-crossing rate above which a quiet block looks like hiss
	DefaultHissLevelDB = -30.0 // dBFS below which the ZCR attenuation applies
	DefaultHissFactor  = 0.5
)

// EnergyConfig configures the pure-Go energy/ZCR fallback VAD model.
type EnergyConfig struct {
	CenterDB    float64
	SlopeDB     float64
	HissZCR     float64
	HissLevelDB float64
	HissFactor  float64
}

// EnergyModel is the pure-Go fallback VAD (design 4.2): block RMS in dBFS
// mapped through a sigmoid to a pseudo-probability, with a zero-crossing
// attenuation for hiss-like blocks (high ZCR at low level).
//
// With CenterDB=-40 the default pos/neg thresholds (0.5/0.35) correspond to
// about -40 dBFS / -41.9 dBFS. It is stateless, so Release is a no-op.
type EnergyModel struct {
	CenterDB    float64
	SlopeDB     float64
	HissZCR     float64
	HissLevelDB float64
	HissFactor  float64
}

// NewEnergyModel returns a model with the given sigmoid centre and slope and
// default hiss-attenuation parameters.
func NewEnergyModel(centerDB, slopeDB float64) *EnergyModel {
	return NewEnergyModelWithConfig(EnergyConfig{
		CenterDB:    centerDB,
		SlopeDB:     slopeDB,
		HissZCR:     DefaultHissZCR,
		HissLevelDB: DefaultHissLevelDB,
		HissFactor:  DefaultHissFactor,
	})
}

// NewEnergyModelWithConfig returns an EnergyModel using cfg, filling unset
// hiss-attenuation parameters with their defaults.
func NewEnergyModelWithConfig(cfg EnergyConfig) *EnergyModel {
	if cfg.HissZCR <= 0 {
		cfg.HissZCR = DefaultHissZCR
	}
	if cfg.HissLevelDB == 0 {
		cfg.HissLevelDB = DefaultHissLevelDB
	}
	if cfg.HissFactor <= 0 {
		cfg.HissFactor = DefaultHissFactor
	}
	return &EnergyModel{
		CenterDB:    cfg.CenterDB,
		SlopeDB:     cfg.SlopeDB,
		HissZCR:     cfg.HissZCR,
		HissLevelDB: cfg.HissLevelDB,
		HissFactor:  cfg.HissFactor,
	}
}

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
	hissZCR := m.HissZCR
	if hissZCR <= 0 {
		hissZCR = DefaultHissZCR
	}
	hissLevel := m.HissLevelDB
	if hissLevel == 0 {
		hissLevel = DefaultHissLevelDB
	}
	hissFactor := m.HissFactor
	if hissFactor <= 0 {
		hissFactor = DefaultHissFactor
	}
	if db < hissLevel && float64(crossings)/float64(len(s)) > hissZCR {
		p *= hissFactor
	}
	return float32(p)
}
