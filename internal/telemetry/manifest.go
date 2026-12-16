package telemetry

import (
	"encoding/json"
	"os"
	"os/exec"
	"runtime"
	"runtime/debug"
	"strings"
)

// Quality flags for a run (design 4.1 item 7, 7.2). Degraded runs are
// excluded from accuracy comparisons.
const (
	QualityOK       = "ok"
	QualityDegraded = "degraded"
)

// ModelRef pins a model version and hash in the manifest.
type ModelRef struct {
	Name    string `json:"name"`
	Version string `json:"version"`
	SHA256  string `json:"sha256"`
}

// Hardware describes the machine a run executed on.
type Hardware struct {
	GOOS      string `json:"goos"`
	GOARCH    string `json:"goarch"`
	NumCPU    int    `json:"num_cpu"`
	GoVersion string `json:"go_version"`
}

// Manifest is run_manifest.json (design 7.2). It deliberately contains no
// wall-clock timestamp so that identical inputs yield identical manifests.
type Manifest struct {
	SchemaVersion   int               `json:"schema_version"`
	GitSHA          string            `json:"git_sha"`
	ConfigHash      string            `json:"config_hash"`
	Models          []ModelRef        `json:"models"`
	DatasetHash     string            `json:"dataset_hash"`
	ClockMode       string            `json:"clock_mode"` // realtime | virtual
	ProviderModes   map[string]string `json:"provider_modes"`
	Seed            int64             `json:"seed"`
	Language        string            `json:"language"`
	SampleRate      int               `json:"sample_rate"`
	Hardware        Hardware          `json:"hardware"`
	Quality         string            `json:"quality"`
	DegradedReasons []string          `json:"degraded_reasons,omitempty"`
}

// NewManifest fills in hardware and git information.
func NewManifest() *Manifest {
	return &Manifest{
		SchemaVersion: 1,
		GitSHA:        GitSHA(),
		Models:        []ModelRef{},
		ProviderModes: map[string]string{},
		SampleRate:    16000,
		Quality:       QualityOK,
		Hardware: Hardware{
			GOOS:      runtime.GOOS,
			GOARCH:    runtime.GOARCH,
			NumCPU:    runtime.NumCPU(),
			GoVersion: runtime.Version(),
		},
	}
}

// Degrade marks the run degraded and records why.
func (m *Manifest) Degrade(reason string) {
	m.Quality = QualityDegraded
	m.DegradedReasons = append(m.DegradedReasons, reason)
}

// WriteFile writes the manifest as indented JSON.
func (m *Manifest) WriteFile(path string) error {
	b, err := json.MarshalIndent(m, "", "  ")
	if err != nil {
		return err
	}
	return os.WriteFile(path, append(b, '\n'), 0o644)
}

// GitSHA resolves the code revision: $VOXFLOW_GIT_SHA, then build info, then
// `git rev-parse HEAD`, else "unknown".
func GitSHA() string {
	if v := os.Getenv("VOXFLOW_GIT_SHA"); v != "" {
		return v
	}
	if bi, ok := debug.ReadBuildInfo(); ok {
		for _, s := range bi.Settings {
			if s.Key == "vcs.revision" && s.Value != "" {
				return s.Value
			}
		}
	}
	if out, err := exec.Command("git", "rev-parse", "HEAD").Output(); err == nil {
		return strings.TrimSpace(string(out))
	}
	return "unknown"
}
