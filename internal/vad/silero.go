package vad

import (
	"fmt"
	"sync"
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
type SileroModel struct {
	runner   SileroRunner
	mu       sync.Mutex
	sessions map[uint32]*sileroSessionState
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
		sessions: make(map[uint32]*sileroSessionState),
	}
}

// Probs implements Model by running one Silero v5 step per block in batch.
func (m *SileroModel) Probs(batch []Block, out []float32) {
	m.mu.Lock()
	defer m.mu.Unlock()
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
		if err != nil {
			out[i] = 0
		} else {
			out[i] = prob
		}
		// Keep last 64 samples of this block as context for the next block.
		copy(st.ctx[:], st.inBuf[sileroInputSamples-sileroContextSamples:])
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
