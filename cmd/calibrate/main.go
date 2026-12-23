// Command calibrate compares a candidate replay scores.json against the locked
// fixed-500 ms G1 baseline and prints a pass/fail G1 gate verdict.
//
//	calibrate -baseline out/baseline-fixed500/scores.json -candidate out/dynamic-prob/scores.json
package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"strings"

	"github.com/sayhi-captain/voxflow/eval/calibrate"
	"github.com/sayhi-captain/voxflow/eval/scorers"
)

type scoreReport struct {
	Experiment string          `json:"experiment_id"`
	Dataset    string          `json:"dataset"`
	Quality    string          `json:"quality"`
	Summary    scorers.Summary `json:"summary"`
}

func main() {
	if err := run(); err != nil {
		_, _ = fmt.Fprintln(os.Stderr, "calibrate:", err)
		os.Exit(1)
	}
}

func run() error {
	var (
		gate     = flag.String("gate", "g1", "gate to evaluate (g1|g2)")
		basePath = flag.String("baseline", "", "path to baseline scores.json (required)")
		candPath = flag.String("candidate", "", "path to candidate arm scores.json (required)")
		outPath  = flag.String("out", "", "optional path to write JSON gate verdict")
	)
	flag.Parse()
	if *basePath == "" || *candPath == "" {
		flag.Usage()
		return fmt.Errorf("-baseline and -candidate are required")
	}

	baseRep, err := loadReport(*basePath)
	if err != nil {
		return fmt.Errorf("load baseline: %w", err)
	}
	candRep, err := loadReport(*candPath)
	if err != nil {
		return fmt.Errorf("load candidate: %w", err)
	}

	switch strings.ToLower(strings.TrimSpace(*gate)) {
	case "g1":
		return runG1(baseRep, candRep, *outPath)
	case "g2":
		return runG2(baseRep, candRep, *outPath)
	default:
		return fmt.Errorf("unknown -gate %q (want g1 or g2)", *gate)
	}
}

func runG1(baseRep, candRep scoreReport, outPath string) error {
	rep := calibrate.CompareG1(baseRep.Summary, candRep.Summary)

	fmt.Printf("G1 Gate Comparison\n")
	fmt.Printf("  baseline  : %s (%s, quality=%s)\n", baseRep.Experiment, baseRep.Dataset, baseRep.Quality)
	fmt.Printf("  candidate : %s (%s, quality=%s)\n", candRep.Experiment, candRep.Dataset, candRep.Quality)
	fmt.Printf("  PIR       : baseline=%s  candidate=%s  rel_reduction=%s\n",
		fmtPtr(rep.BaselinePIR, "%.3f"),
		fmtPtr(rep.CandidatePIR, "%.3f"),
		fmtPct(rep.RelativePIRReduction))
	fmt.Printf("  Gap P50   : baseline=%s ms  candidate=%s ms  delta=%s ms\n",
		fmtPtr(rep.BaselineGapP50Ms, "%.1f"),
		fmtPtr(rep.CandidateGapP50Ms, "%.1f"),
		fmtSigned(rep.ResponseGapDeltaMs, "%.1f"))
	if rep.Passed {
		fmt.Printf("  verdict   : PASS\n")
	} else {
		fmt.Printf("  verdict   : FAIL\n")
		for _, r := range rep.Reasons {
			fmt.Printf("    - %s\n", r)
		}
	}

	if outPath != "" {
		b, err := json.MarshalIndent(rep, "", "  ")
		if err != nil {
			return err
		}
		if err := os.WriteFile(outPath, append(b, '\n'), 0o644); err != nil {
			return err
		}
	}
	if !rep.Passed {
		os.Exit(2)
	}
	return nil
}

func runG2(baseRep, candRep scoreReport, outPath string) error {
	rep := calibrate.CompareG2(baseRep.Summary, candRep.Summary, calibrate.DefaultG2Thresholds())

	fmt.Printf("G2 Gate Comparison\n")
	fmt.Printf("  baseline  : %s (%s, quality=%s)\n", baseRep.Experiment, baseRep.Dataset, baseRep.Quality)
	fmt.Printf("  candidate : %s (%s, quality=%s)\n", candRep.Experiment, candRep.Dataset, candRep.Quality)
	fmt.Printf("  Recall    : baseline=%s  candidate=%s\n",
		fmtPct(baseRep.Summary.InterruptionRecall),
		fmtPct(candRep.Summary.InterruptionRecall))
	fmt.Printf("  FBR       : baseline=%s  candidate=%s  rel_reduction=%s\n",
		fmtPct(baseRep.Summary.FBR),
		fmtPct(candRep.Summary.FBR),
		fmtPct(rep.FBRRelativeReduction))
	fmt.Printf("  Stop P50  : baseline=%s ms  candidate=%s ms\n",
		fmtPtr(baseRep.Summary.TimeToStopP50, "%.1f"),
		fmtPtr(candRep.Summary.TimeToStopP50, "%.1f"))
	fmt.Printf("  Stop P95  : baseline=%s ms  candidate=%s ms\n",
		fmtPtr(baseRep.Summary.TimeToStopP95, "%.1f"),
		fmtPtr(candRep.Summary.TimeToStopP95, "%.1f"))
	fmt.Printf("  Resume    : candidate=%s\n", fmtPct(candRep.Summary.FalseInterruptResumeRate))
	if rep.Pass {
		fmt.Printf("  verdict   : PASS\n")
	} else {
		fmt.Printf("  verdict   : FAIL\n")
		for _, r := range rep.Failures {
			fmt.Printf("    - %s\n", r)
		}
	}

	if outPath != "" {
		b, err := json.MarshalIndent(rep, "", "  ")
		if err != nil {
			return err
		}
		if err := os.WriteFile(outPath, append(b, '\n'), 0o644); err != nil {
			return err
		}
	}
	if !rep.Pass {
		os.Exit(2)
	}
	return nil
}

func loadReport(path string) (scoreReport, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return scoreReport{}, err
	}
	var r scoreReport
	if err := json.Unmarshal(b, &r); err != nil {
		return scoreReport{}, err
	}
	return r, nil
}

func fmtPtr(p *float64, format string) string {
	if p == nil {
		return "n/a"
	}
	return fmt.Sprintf(format, *p)
}

func fmtPct(p *float64) string {
	if p == nil {
		return "n/a"
	}
	return fmt.Sprintf("%.1f%%", *p*100)
}

func fmtSigned(p *float64, format string) string {
	if p == nil {
		return "n/a"
	}
	return fmt.Sprintf("%+"+format[1:], *p)
}
