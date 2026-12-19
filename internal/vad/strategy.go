package vad

import (
	"errors"
	"fmt"
	"strings"
)

// VAD strategy identifiers selected via configuration.
const (
	StrategyEnergy = "energy" // Pure-Go energy + ZCR hiss-attenuation model (active default)
	StrategySilero = "silero" // Phase 1: in-process Silero v5 ONNX VAD
)

// ErrModelNotImplemented is returned when a planned Phase 1+ ML VAD strategy
// is selected without its runtime model adapter compiled/registered.
var ErrModelNotImplemented = errors.New("vad: model strategy not yet implemented")

// NewModel constructs a VAD Model strategy by name.
func NewModel(strategy string, energyCfg EnergyConfig) (Model, error) {
	return NewModelWithSilero(strategy, energyCfg, SileroConfig{})
}

// NewModelWithSilero constructs a VAD Model strategy by name with optional
// Silero ONNX configuration.
func NewModelWithSilero(strategy string, energyCfg EnergyConfig, sileroCfg SileroConfig) (Model, error) {
	switch strings.ToLower(strings.TrimSpace(strategy)) {
	case "", StrategyEnergy:
		return NewEnergyModelWithConfig(energyCfg), nil
	case StrategySilero:
		return NewSileroModel(sileroCfg)
	default:
		return nil, fmt.Errorf("vad: unknown strategy %q", strategy)
	}
}
