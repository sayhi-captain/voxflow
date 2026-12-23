// Command replay runs an annotated dataset through the kernel and scores it
// (design section 8: cmd/replay). With the default virtual clock the run is
// repeatable bit-for-bit; -realtime paces the audio at wall-clock speed.
//
//	replay -dataset out/pause-set/manifest.json -out out/baseline-fixed500 -fixed-ms 500
package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"time"

	"github.com/sayhi-captain/voxflow/eval/dataset"
	"github.com/sayhi-captain/voxflow/eval/scorers"
	"github.com/sayhi-captain/voxflow/internal/arbiter"
	"github.com/sayhi-captain/voxflow/internal/audio"
	"github.com/sayhi-captain/voxflow/internal/experiment"
	"github.com/sayhi-captain/voxflow/internal/inference"
	"github.com/sayhi-captain/voxflow/internal/provider"
	"github.com/sayhi-captain/voxflow/internal/replay"
	"github.com/sayhi-captain/voxflow/internal/telemetry"
	"github.com/sayhi-captain/voxflow/internal/vad"
)

func main() {
	if err := run(); err != nil {
		_, _ = fmt.Fprintln(os.Stderr, "replay:", err)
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
		dsPath         = flag.String("dataset", "", "dataset manifest.json (required)")
		outDir         = flag.String("out", "out/replay", "output directory")
		cfgPath        = flag.String("config", "", "optional JSON config overriding defaults")
		arm            = flag.String("arm", "", "override endpoint.arm (fixed|dynamic_lexical|dynamic_prob)")
		fixedMs        = flag.Int("fixed-ms", 0, "override endpoint.fixed_silence_ms")
		vadStrategy    = flag.String("vad-strategy", vad.StrategyEnergy, "VAD strategy (energy|silero)")
		sileroModel    = flag.String("silero-model", "", "path to Silero v5 ONNX model when -vad-strategy=silero")
		bargeStrategy  = flag.String("barge-strategy", "", "override barge-in strategy (disabled|vad_only|two_stage)")
		inferSock      = flag.String("infer-sock", "", "inference worker UDS path or host:port for dynamic_prob / backchannel")
		inferTimeoutMs = flag.Int("infer-timeout-ms", 150, "per-request inference deadline in ms")
		asrDir         = flag.String("asr-dir", "", "optional directory of <id>.asr.json deterministic ASR transcripts")
		useAnnASR      = flag.Bool("ann-asr", false, "derive realistic streaming ReplayASR events from annotation span transcripts when no <id>.asr.json exists")
		requireText    = flag.Bool("require-text", false, "enable live-parity RequireText (450 ms audio-text sync barrier)")
		packetMs       = flag.Int("packet-ms", 20, "ingress packet size fed to the re-framer")
		tailMs         = flag.Int("tail-ms", 3000, "silence appended after each file")
		realtime       = flag.Bool("realtime", false, "pace audio at wall-clock speed (slow)")
		limit          = flag.Int("limit", 0, "score only the first N items (0 = all)")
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
	if *arm != "" {
		cfg.Endpoint.Arm = *arm
		cfg.ExperimentID = *arm
	}
	if *fixedMs > 0 {
		cfg.Endpoint.FixedSilenceMs = *fixedMs
		if cfg.Endpoint.Arm == experiment.ArmFixed {
			cfg.ExperimentID = fmt.Sprintf("fixed-%dms", *fixedMs)
		}
	}
	if *realtime {
		cfg.Clock = experiment.ClockRealtime
	}
	if err := cfg.Validate(); err != nil {
		return err
	}

	var (
		predictor   provider.TurnPredictor
		backchannel provider.BackchannelClassifier
	)
	if *inferSock != "" {
		cli, err := inference.NewClient(inference.Config{
			Address:      *inferSock,
			Timeout:      time.Duration(*inferTimeoutMs) * time.Millisecond,
			ExperimentID: cfg.ExperimentID,
		})
		if err != nil {
			return err
		}
		predictor = cli
		backchannel = cli
	}
	var bargeCfg arbiter.BargeConfig
	if *bargeStrategy != "" {
		bargeCfg = arbiter.DefaultBargeConfig()
		bargeCfg.Strategy = *bargeStrategy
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
	man.Models = []telemetry.ModelRef{{Name: "vad-" + *vadStrategy, Version: "builtin", SHA256: ""}}
	asrMode := provider.ModeMock
	if *asrDir != "" || *useAnnASR {
		asrMode = "replay"
	}
	man.ProviderModes = map[string]string{
		"asr": asrMode, "llm": provider.ModeMock, "tts": provider.ModeMock,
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
		asrEvents, err := loadItemASREvents(*asrDir, it.ID, ld.Ann, *useAnnASR)
		if err != nil {
			return fmt.Errorf("%s: load asr: %w", it.ID, err)
		}
		res, err := replay.Run(cfg, pcm, replay.Options{
			PacketMs:        *packetMs,
			TailMs:          *tailMs,
			Realtime:        *realtime,
			Manifest:        nil,
			ASREvents:       asrEvents,
			VADStrategy:     *vadStrategy,
			SileroModelPath: *sileroModel,
			Predictor:       predictor,
			Backchannel:     backchannel,
			BargeCfg:        bargeCfg,
			RequireText:     *requireText,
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
	isG1Baseline := cfg.Endpoint.Arm == experiment.G1BaselineArm && cfg.Endpoint.FixedSilenceMs == experiment.G1BaselineFixedSilenceMs
	gateNotes := map[string]string{
		"G1":           "relative PIR reduction >= 50% vs locked fixed-500 baseline, median response gap <= baseline + 100 ms",
		"require_text": fmt.Sprintf("%t", *requireText),
		"asr_mode":     asrMode,
	}
	if isG1Baseline {
		gateNotes["G1_baseline"] = "locked: fixed 500 ms (design 4.4)"
	} else {
		gateNotes["G1_baseline"] = fmt.Sprintf("non-baseline arm (%s, fixed_silence_ms=%d); G1 baseline is locked to %s %d ms", cfg.Endpoint.Arm, cfg.Endpoint.FixedSilenceMs, experiment.G1BaselineArm, experiment.G1BaselineFixedSilenceMs)
	}
	rep := report{
		Experiment: cfg.ExperimentID, Dataset: ds.Name, Quality: man.Quality, Excluded: excluded, Summary: sum,
		Gate: gateNotes,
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

func loadItemASREvents(asrDir, id string, ann *dataset.Annotation, useAnnFallback bool) ([]replay.ASREvent, error) {
	if asrDir != "" {
		p := filepath.Join(asrDir, id+".asr.json")
		if b, err := os.ReadFile(p); err == nil {
			var evs []replay.ASREvent
			if err := json.Unmarshal(b, &evs); err != nil {
				return nil, err
			}
			return evs, nil
		} else if !os.IsNotExist(err) {
			return nil, err
		}
	}
	if useAnnFallback && ann != nil {
		return replay.ASREventsFromAnnotation(ann), nil
	}
	return nil, nil
}

func writeTimeline(path string, evs []telemetry.Event) error {
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	if err := telemetry.WriteJSONL(f, evs); err != nil {
		_ = f.Close()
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
	if s.InterruptSpans > 0 || s.QuietSpans > 0 {
		fmt.Printf("Interruption recall %s  (%d interrupt spans)\n", f(s.InterruptionRecall, "%.3f"), s.InterruptSpans)
		fmt.Printf("False barge-in FBR %s  (%d quiet/backchannel spans)\n", f(s.FBR, "%.3f"), s.QuietSpans)
		fmt.Printf("Time-to-stop       P50 %s ms   P95 %s ms\n", f(s.TimeToStopP50, "%.1f"), f(s.TimeToStopP95, "%.1f"))
	}
}
