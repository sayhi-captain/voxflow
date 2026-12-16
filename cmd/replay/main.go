// Command replay runs an annotated dataset through the Phase-0 kernel and
// scores it (design section 8: cmd/replay). With the default virtual clock the
// run is repeatable bit-for-bit; -realtime paces the audio at wall-clock speed.
//
//	replay -dataset out/pause-set/manifest.json -out out/baseline-fixed500 -fixed-ms 500
package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"path/filepath"

	"github.com/sayhi-captain/voxflow/eval/dataset"
	"github.com/sayhi-captain/voxflow/eval/scorers"
	"github.com/sayhi-captain/voxflow/internal/audio"
	"github.com/sayhi-captain/voxflow/internal/experiment"
	"github.com/sayhi-captain/voxflow/internal/provider"
	"github.com/sayhi-captain/voxflow/internal/replay"
	"github.com/sayhi-captain/voxflow/internal/telemetry"
)

func main() {
	if err := run(); err != nil {
		fmt.Fprintln(os.Stderr, "replay:", err)
		os.Exit(1)
	}
}

type report struct {
	Experiment string            `json:"experiment_id"`
	Dataset    string            `json:"dataset"`
	Quality    string            `json:"quality"`
	Excluded   []string          `json:"excluded_degraded_files,omitempty"`
	Summary    scorers.Summary   `json:"summary"`
	Gate       map[string]string `json:"gate_notes"`
}

func run() error {
	var (
		dsPath   = flag.String("dataset", "", "dataset manifest.json (required)")
		outDir   = flag.String("out", "out/replay", "output directory")
		cfgPath  = flag.String("config", "", "optional JSON config overriding defaults")
		fixedMs  = flag.Int("fixed-ms", 0, "override endpoint.fixed_silence_ms")
		packetMs = flag.Int("packet-ms", 20, "ingress packet size fed to the re-framer")
		tailMs   = flag.Int("tail-ms", 3000, "silence appended after each file")
		realtime = flag.Bool("realtime", false, "pace audio at wall-clock speed (slow)")
		limit    = flag.Int("limit", 0, "score only the first N items (0 = all)")
	)
	flag.Parse()
	if *dsPath == "" {
		flag.Usage()
		return fmt.Errorf("-dataset is required")
	}

	cfg := experiment.Default()
	if *cfgPath != "" {
		var err error
		if cfg, err = experiment.Load(*cfgPath); err != nil {
			return err
		}
	}
	if *fixedMs > 0 {
		cfg.Endpoint.FixedSilenceMs = *fixedMs
		cfg.ExperimentID = fmt.Sprintf("fixed-%dms", *fixedMs)
	}
	if *realtime {
		cfg.Clock = experiment.ClockRealtime
	}
	if err := cfg.Validate(); err != nil {
		return err
	}

	ds, err := dataset.LoadManifest(*dsPath)
	if err != nil {
		return err
	}
	items := ds.Items
	if *limit > 0 && *limit < len(items) {
		items = items[:*limit]
	}

	man := telemetry.NewManifest()
	man.ConfigHash = cfg.Hash()
	man.DatasetHash = ds.Hash
	man.ClockMode = cfg.Clock
	man.Seed = cfg.Seed
	man.Language = ds.Lang
	man.Models = []telemetry.ModelRef{{Name: "vad-energy", Version: "builtin", SHA256: ""}}
	man.ProviderModes = map[string]string{
		"asr": provider.ModeMock, "llm": provider.ModeMock, "tts": provider.ModeMock,
	}

	tlDir := filepath.Join(*outDir, "timelines")
	if err := os.MkdirAll(tlDir, 0o755); err != nil {
		return err
	}

	var scores []scorers.FileScore
	var excluded []string
	for _, it := range items {
		ld, err := ds.Resolve(it)
		if err != nil {
			return err
		}
		pcm, err := audio.LoadWAV16k(ld.AudioPath)
		if err != nil {
			return err
		}
		res, err := replay.Run(cfg, pcm, replay.Options{
			PacketMs: *packetMs, TailMs: *tailMs, Realtime: *realtime, Manifest: nil,
		})
		if err != nil {
			return fmt.Errorf("%s: %w", it.ID, err)
		}
		if err := writeTimeline(filepath.Join(tlDir, it.ID+".jsonl"), res.Events); err != nil {
			return err
		}
		if res.Discontinuities > 0 {
			// Degraded runs are excluded from comparisons (design 4.1 item 7).
			man.Degrade(fmt.Sprintf("%s: %d pts discontinuities", it.ID, res.Discontinuities))
			excluded = append(excluded, it.ID)
			continue
		}
		scores = append(scores, scorers.ScoreFile(scorers.Input{
			Ann: ld.Ann, Events: res.Events,
			WMinMs: float64(cfg.Endpoint.WMinMs), TIntMs: float64(cfg.Barge.TIntMs),
		}))
	}

	sum := scorers.Aggregate(scores)
	rep := report{
		Experiment: cfg.ExperimentID, Dataset: ds.Name, Quality: man.Quality, Excluded: excluded, Summary: sum,
		Gate: map[string]string{
			"G1": "relative PIR reduction >= 50% vs this fixed-500 baseline, median response gap <= baseline + 100 ms",
		},
	}
	if ds.Synthetic {
		rep.Gate["synthetic"] = "dataset is synthetic: plumbing/regression only, do not freeze gates from these numbers"
	}
	if err := writeJSON(filepath.Join(*outDir, "scores.json"), rep); err != nil {
		return err
	}
	if err := man.WriteFile(filepath.Join(*outDir, "run_manifest.json")); err != nil {
		return err
	}
	printSummary(cfg, ds, sum, man.Quality)
	return nil
}

func writeTimeline(path string, evs []telemetry.Event) error {
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	if err := telemetry.WriteJSONL(f, evs); err != nil {
		f.Close()
		return err
	}
	return f.Close()
}

func writeJSON(path string, v any) error {
	b, err := json.MarshalIndent(v, "", "  ")
	if err != nil {
		return err
	}
	return os.WriteFile(path, append(b, '\n'), 0o644)
}

func f(p *float64, format string) string {
	if p == nil {
		return "n/a"
	}
	return fmt.Sprintf(format, *p)
}

func printSummary(cfg experiment.Config, ds *dataset.Manifest, s scorers.Summary, quality string) {
	fmt.Printf("experiment   %s (config %s)\n", cfg.ExperimentID, cfg.Hash()[:12])
	fmt.Printf("dataset      %s (%d files, hash %s)", ds.Name, s.Files, ds.Hash[:12])
	if ds.Synthetic {
		fmt.Print("  [synthetic]")
	}
	fmt.Printf("\nclock        %s   quality %s\n\n", cfg.Clock, quality)
	fmt.Printf("PIR (audio)        %s  (%d pause spans)\n", f(s.PIR, "%.3f"), s.PauseSpans)
	fmt.Printf("PIR (commit)       %s\n", f(s.PIRCommit, "%.3f"))
	fmt.Printf("Response gap       P50 %s ms   P95 %s ms  (%d eot, %d unanswered)\n",
		f(s.ResponseGapP50, "%.1f"), f(s.ResponseGapP95, "%.1f"), s.EOTSpans, s.NoResponse)
	fmt.Printf("Excess wait        P50 %s ms   P95 %s ms\n", f(s.ExcessWaitP50, "%.1f"), f(s.ExcessWaitP95, "%.1f"))
}
