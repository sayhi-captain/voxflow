package config

import (
	"net"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"time"

	"github.com/sayhi-captain/voxflow/internal/arbiter"
	"github.com/sayhi-captain/voxflow/internal/vad"
)

const strategyAuto = "auto"

// defaultMinSilenceMs is the energy-VAD tail; Silero is stable with less.
const (
	defaultMinSilenceMs = 224
	sileroMinSilenceMs  = 128
)

// searchDirs lists conventional locations for bundled assets, in priority
// order: working dir, next to the executable, and the container mount.
func searchDirs(sub string) []string {
	dirs := []string{sub}
	if exe, err := os.Executable(); err == nil {
		dirs = append(dirs, filepath.Join(filepath.Dir(exe), sub))
	}
	return append(dirs, filepath.Join(string(filepath.Separator), sub))
}

// findFile returns the first existing regular file among candidates.
func findFile(candidates ...string) string {
	for _, c := range candidates {
		if fi, err := os.Stat(c); err == nil && !fi.IsDir() {
			return c
		}
	}
	return ""
}

// findSocket returns the first live, dialable unix socket among candidates.
func findSocket(candidates ...string) string {
	for _, c := range candidates {
		fi, err := os.Stat(c)
		if err != nil || fi.Mode()&os.ModeSocket == 0 {
			continue
		}
		conn, err := net.DialTimeout("unix", c, 50*time.Millisecond)
		if err != nil {
			continue
		}
		_ = conn.Close()
		return c
	}
	return ""
}

// resolveAuto derives runtime defaults and picks the best VAD and endpointing
// implementations the host supports (Silero VAD when model + runtime are
// available, dynamic_prob when an inference worker socket is reachable).
func (c *Config) resolveAuto() {
	if c.Server.MaxCalls == 0 {
		c.Server.MaxCalls = max(4, runtime.NumCPU()*2)
	}
	c.resolveVAD()
	if strings.TrimSpace(c.Inference.SocketPath) == "" {
		c.Inference.SocketPath = findSocket("/run/voice/infer.sock", "run/infer.sock")
	}
	if strings.TrimSpace(c.Inference.BCAddress) == "" {
		var bcCands []string
		if sock := strings.TrimSpace(c.Inference.SocketPath); sock != "" &&
			!strings.HasPrefix(sock, "http://") && !strings.HasPrefix(sock, "https://") &&
			(strings.HasPrefix(sock, "/") || strings.HasPrefix(sock, "unix://") || !strings.Contains(sock, ":")) {
			clean := strings.TrimPrefix(sock, "unix://")
			bcCands = append(bcCands, filepath.Join(filepath.Dir(clean), "infer-bc.sock"))
		}
		bcCands = append(bcCands, "/run/voice/infer-bc.sock", "run/infer-bc.sock")
		c.Inference.BCAddress = findSocket(bcCands...)
	}
	if strings.TrimSpace(c.Inference.SocketPath) != "" {
		c.endpointStrategy = arbiter.StrategyDynamicProb
	} else {
		c.endpointStrategy = arbiter.StrategyDynamicLexical
	}
}

func (c *Config) resolveVAD() {
	c.vadStrategy = vad.StrategyEnergy
	path := strings.TrimSpace(c.VAD.SileroModelPath)
	if path != "" {
		path = findFile(path)
	} else {
		var cands []string
		for _, d := range searchDirs("models") {
			cands = append(cands, filepath.Join(d, "silero_vad.onnx"))
		}
		path = findFile(cands...)
	}
	if path != "" && sileroUsable(path) {
		c.vadStrategy = vad.StrategySilero
		c.VAD.SileroModelPath = path
	}
	if c.vadStrategy == vad.StrategySilero && c.VAD.MinSilenceMs == defaultMinSilenceMs {
		c.VAD.MinSilenceMs = sileroMinSilenceMs
	}
}

// VADStrategy returns the auto-detected VAD strategy ("silero" or "energy").
func (c Config) VADStrategy() string {
	if c.vadStrategy == "" {
		return vad.StrategyEnergy
	}
	return c.vadStrategy
}

// EndpointStrategy returns the auto-detected endpoint strategy
// ("dynamic_prob" or "dynamic_lexical").
func (c Config) EndpointStrategy() string {
	if c.endpointStrategy == "" {
		return arbiter.StrategyDynamicLexical
	}
	return c.endpointStrategy
}

// sileroUsable reports whether this build can actually load the model (the
// ONNX runtime is optional behind a build tag).
func sileroUsable(path string) bool {
	m, err := vad.NewModelWithSilero(vad.StrategySilero, vad.EnergyConfig{}, vad.SileroConfig{ModelPath: path})
	if err != nil {
		return false
	}
	if cl, ok := m.(interface{ Close() error }); ok {
		_ = cl.Close()
	}
	return true
}
