package vad

import (
	"fmt"
	"math"
	"sync"
	"sync/atomic"
)

const (
	// Silero v5 16 kHz framing parameters (512-sample chunk + 64-sample context).
	sileroChunkSamples   = 512
	sileroContextSamples = 64
	sileroInputSamples   = sileroChunkSamples + sileroContextSamples
	sileroStateLen       = 2 * 1 * 128 // [2, 1, 128] float32 LSTM state
)

// SileroConfig configures the in-process Silero ONNX VAD model.
type SileroConfig struct {
	ModelPath string
}

// SileroRunner executes a single Silero v5 forward step on a 576-sample
// normalized float32 input and updates the flattened [2, 1, 128] LSTM state.
type SileroRunner interface {
	RunStep(input []float32, state []float32) (prob float32, err error)
	Close() error
}

// SileroRunnerFactory constructs a SileroRunner for modelPath.
type SileroRunnerFactory func(modelPath string) (SileroRunner, error)

var (
	sileroFactoryMu sync.RWMutex
	sileroFactory   SileroRunnerFactory
)

// RegisterSileroRunner registers an in-process Silero ONNX runtime backend
// (wired automatically by build-tagged silero_onnx builds or tests).
func RegisterSileroRunner(fn SileroRunnerFactory) {
	sileroFactoryMu.Lock()
	sileroFactory = fn
	sileroFactoryMu.Unlock()
}

type sileroSessionState struct {
	ctx   [sileroContextSamples]float32
	state [sileroStateLen]float32
	inBuf [sileroInputSamples]float32
}

// SileroModel implements vad.Model for Silero v5 (16 kHz, 512-sample blocks),
// maintaining per-session LSTM hidden state and 64-sample context windows.
// If the underlying native runner fails, times out, or emits a non-finite
// probability, SileroModel falls back to an in-process EnergyModel for that
// block instead of silently returning 0 (which would deafen the session) and
// notifies any registered error callback.
type SileroModel struct {
	runner   SileroRunner
	fallback *EnergyModel

	mu       sync.Mutex
	sessions map[uint32]*sileroSessionState
	onError  func(error)
	fbBlock  [1]Block
	fbOut    [1]float32

	errCount atomic.Uint64
}

var _ Model = (*SileroModel)(nil)

// NewSileroModel builds an in-process SileroModel using the registered
// SileroRunnerFactory (e.g. ONNX Runtime via -tags silero_onnx).
func NewSileroModel(cfg SileroConfig) (*SileroModel, error) {
	sileroFactoryMu.RLock()
	fn := sileroFactory
	sileroFactoryMu.RUnlock()
	if fn == nil {
		return nil, fmt.Errorf("%w: %s (build with -tags silero_onnx and set VOXFLOW_SILERO_MODEL_PATH, or run via Docker)", ErrModelNotImplemented, StrategySilero)
	}
	runner, err := fn(cfg.ModelPath)
	if err != nil {
		return nil, fmt.Errorf("vad: init silero runner: %w", err)
	}
	return NewSileroModelWithRunner(runner), nil
}

// NewSileroModelWithRunner constructs a SileroModel backed by a caller-supplied
// SileroRunner (useful for tests and custom ONNX runtimes).
func NewSileroModelWithRunner(runner SileroRunner) *SileroModel {
	return &SileroModel{
		runner:   runner,
		fallback: NewEnergyModel(-32, 6),
		sessions: make(map[uint32]*sileroSessionState),
	}
}

// WithErrorCallback registers a non-blocking callback invoked whenever
// SileroRunner fails or produces a non-finite probability and SileroModel
// falls back to EnergyModel.
func (m *SileroModel) WithErrorCallback(fn func(error)) *SileroModel {
	m.mu.Lock()
	m.onError = fn
	m.mu.Unlock()
	return m
}

// Errors returns the cumulative number of runner errors / non-finite outputs
// that triggered energy-VAD fallback.
func (m *SileroModel) Errors() uint64 {
	return m.errCount.Load()
}

// Probs implements Model by running one Silero v5 step per block in batch.
func (m *SileroModel) Probs(batch []Block, out []float32) {
	var firstErr error
	var cb func(error)

	m.mu.Lock()
	cb = m.onError
	for i, b := range batch {
		st := m.sessions[b.Session]
		if st == nil {
			st = &sileroSessionState{}
			m.sessions[b.Session] = st
		}
		copy(st.inBuf[:sileroContextSamples], st.ctx[:])
		n := len(b.Samples)
		if n > sileroChunkSamples {
			n = sileroChunkSamples
		}
		for j := 0; j < n; j++ {
			st.inBuf[sileroContextSamples+j] = float32(b.Samples[j]) / 32768.0
		}
		for j := n; j < sileroChunkSamples; j++ {
			st.inBuf[sileroContextSamples+j] = 0
		}
		prob, err := m.runner.RunStep(st.inBuf[:], st.state[:])
		if err == nil && (math.IsNaN(float64(prob)) || math.IsInf(float64(prob), 0)) {
			err = fmt.Errorf("vad: silero returned non-finite probability: %v", prob)
		}
		if err != nil {
			m.errCount.Add(1)
			if firstErr == nil {
				firstErr = err
			}
			m.fbBlock[0] = b
			m.fallback.Probs(m.fbBlock[:], m.fbOut[:])
			out[i] = m.fbOut[0]
		} else {
			if prob < 0 {
				prob = 0
			} else if prob > 1 {
				prob = 1
			}
			out[i] = prob
		}
		// Keep last 64 samples of this block as context for the next block.
		copy(st.ctx[:], st.inBuf[sileroInputSamples-sileroContextSamples:])
	}
	m.mu.Unlock()

	if firstErr != nil && cb != nil {
		cb(firstErr)
	}
}

// Release frees the per-session Silero LSTM hidden state and context window.
func (m *SileroModel) Release(session uint32) {
	m.mu.Lock()
	delete(m.sessions, session)
	m.mu.Unlock()
}

// Close releases the underlying runner resources.
func (m *SileroModel) Close() error {
	if m.runner != nil {
		return m.runner.Close()
	}
	return nil
}
