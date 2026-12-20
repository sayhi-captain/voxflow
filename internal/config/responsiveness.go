package config

import "math"

const defaultResponsiveness = 0.5

// EffectiveResponsiveness returns the configured responsiveness in [0,1], or
// 0.5 (balanced) when unset.
func (c Config) EffectiveResponsiveness() float64 {
	if c.Session.Responsiveness == nil {
		return defaultResponsiveness
	}
	return *c.Session.Responsiveness
}

// applyResponsiveness maps a single continuous knob r in [0.0, 1.0]
// (0.0 = most patient, 0.5 = balanced, 1.0 = snappiest) onto endpointing
// and barge-in baselines without discrete preset enums.
func applyResponsiveness(cfg *Config, r float64) {
	if r < 0 {
		r = 0
	} else if r > 1 {
		r = 1
	}
	lerp := func(a, b float64) float64 { return a + (b-a)*r }
	lerpInt := func(a, b int) int { return int(math.Round(lerp(float64(a), float64(b)))) }

	cfg.Endpoint.PHi = math.Round(lerp(0.92, 0.76)*100) / 100
	cfg.Endpoint.PLo = math.Round(lerp(0.58, 0.32)*100) / 100
	cfg.Endpoint.WMinMs = lerpInt(300, 150)
	cfg.Endpoint.WMaxMs = lerpInt(1700, 900)
	cfg.BargeIn.OnsetGateMs = lerpInt(128, 64)
	cfg.BargeIn.DVerifyMs = lerpInt(360, 180)
	cfg.BargeIn.DLongMs = lerpInt(760, 360)
	cfg.BargeIn.FalseInterruptResumeMs = lerpInt(700, 420)
	cfg.BargeIn.BCThreshold = math.Round(lerp(0.70, 0.84)*100) / 100
}
