package vad

import (
	"errors"
	"fmt"
	"strings"
)

// VAD strategy identifiers selected via configuration.
const (
	StrategyEnergy = "energy" // Pure-Go energy + ZCR hiss-attenuation model (active default)
	StrategySilero = "silero" // Phase 1: in-process Silero ONNX VAD (placeholder)
)

// ErrModelNotImplemented is returned when a planned Phase 1+ ML VAD strategy
// is selected before its runtime model adapter is wired in.
var ErrModelNotImplemented = errors.New("vad: model strategy not yet implemented")

// SileroModel is the Phase 1 placeholder strategy for in-process Silero ONNX
// VAD (design v2 section 4.2; DetectVAD runs in-process rather than in the
// inference worker).
type SileroModel struct{}

var _ Model = (*SileroModel)(nil)

// Probs implements Model (placeholder until Phase 1 ONNX integration).
func (*SileroModel) Probs(_ []Block, out []float32) {
	// TODO(phase1): run in-process Silero ONNX LSTM inference per session.
	clear(out)
}

// Release implements Model.
func (*SileroModel) Release(uint32) {
	// TODO(phase1): free per-session Silero LSTM hidden state.
}

// NewModel constructs a VAD Model strategy by name.
func NewModel(strategy string, energyCfg EnergyConfig) (Model, error) {
	switch strings.ToLower(strings.TrimSpace(strategy)) {
	case "", StrategyEnergy:
		return NewEnergyModelWithConfig(energyCfg), nil
	case StrategySilero:
		return nil, fmt.Errorf("%w: %s (planned for Phase 1 in-process Silero ONNX)", ErrModelNotImplemented, StrategySilero)
	default:
		return nil, fmt.Errorf("vad: unknown strategy %q", strategy)
	}
}
