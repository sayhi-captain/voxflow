// Package calibrate evaluates the Phase 1 G1 gate (relative PIR reduction >= 50%
// vs the locked fixed-500 ms baseline and median Response Gap <= baseline + 100 ms)
// and performs (p_hi, p_lo) threshold grid search on annotated datasets.
package calibrate

import (
	"fmt"
	"math"
	"sort"

	"github.com/sayhi-captain/voxflow/eval/dataset"
	"github.com/sayhi-captain/voxflow/eval/scorers"
	"github.com/sayhi-captain/voxflow/internal/clock"
	"github.com/sayhi-captain/voxflow/internal/experiment"
	"github.com/sayhi-captain/voxflow/internal/provider"
	"github.com/sayhi-captain/voxflow/internal/replay"
)

const (
	// G1MinPIRReduction is the required relative PIR reduction (50%).
	G1MinPIRReduction = 0.50
	// G1MaxResponseGapDeltaMs is the allowed median response gap increase (100 ms).
	G1MaxResponseGapDeltaMs = 100.0
)

// G1Report is the structured G1 gate verdict comparing a candidate arm against
// the locked fixed-500 ms baseline.
type G1Report struct {
	Passed               bool     `json:"passed"`
	BaselinePIR          *float64 `json:"baseline_pir"`
	CandidatePIR         *float64 `json:"candidate_pir"`
	RelativePIRReduction *float64 `json:"relative_pir_reduction"`
	BaselineGapP50Ms     *float64 `json:"baseline_gap_p50_ms"`
	CandidateGapP50Ms    *float64 `json:"candidate_gap_p50_ms"`
	ResponseGapDeltaMs   *float64 `json:"response_gap_delta_ms"`
	Reasons              []string `json:"reasons,omitempty"`
}

// CompareG1 evaluates candidate against baseline using the design G1 gate.
func CompareG1(baseline, candidate scorers.Summary) G1Report {
	rep := G1Report{
		BaselinePIR:       baseline.PIR,
		CandidatePIR:      candidate.PIR,
		BaselineGapP50Ms:  baseline.ResponseGapP50,
		CandidateGapP50Ms: candidate.ResponseGapP50,
	}

	pirOK := false
	if baseline.PIR == nil || candidate.PIR == nil {
		rep.Reasons = append(rep.Reasons, "missing PIR metric (no pause spans)")
	} else if *baseline.PIR <= 0 {
		rep.Reasons = append(rep.Reasons, "baseline PIR is 0; relative reduction undefined")
	} else {
		red := (*baseline.PIR - *candidate.PIR) / *baseline.PIR
		rep.RelativePIRReduction = &red
		if red >= G1MinPIRReduction {
			pirOK = true
		} else {
			rep.Reasons = append(rep.Reasons, fmt.Sprintf("relative PIR reduction %.1f%% < required %.0f%%", red*100, G1MinPIRReduction*100))
		}
	}

	gapOK := false
	if baseline.ResponseGapP50 == nil || candidate.ResponseGapP50 == nil {
		rep.Reasons = append(rep.Reasons, "missing response_gap_p50_ms metric")
	} else {
		delta := *candidate.ResponseGapP50 - *baseline.ResponseGapP50
		rep.ResponseGapDeltaMs = &delta
		if delta <= G1MaxResponseGapDeltaMs {
			gapOK = true
		} else {
			rep.Reasons = append(rep.Reasons, fmt.Sprintf("median response gap delta +%.1f ms > allowed +%.0f ms", delta, G1MaxResponseGapDeltaMs))
		}
	}

	rep.Passed = pirOK && gapOK
	return rep
}

// SampleItem holds preloaded audio, annotation, and optional ASR/predictor inputs
// for fast repeated grid-search sweeps.
type SampleItem struct {
	ID        string
	PCM       []int16
	Ann       *dataset.Annotation
	ASREvents []replay.ASREvent
	Predictor func(clk clock.Clock) provider.TurnPredictor
}

// GridPoint is one evaluated (p_hi, p_lo) candidate.
type GridPoint struct {
	PHi     float64         `json:"p_hi"`
	PLo     float64         `json:"p_lo"`
	Summary scorers.Summary `json:"summary"`
	Gate    G1Report        `json:"gate"`
}

// GridSearch sweeps valid (p_hi, p_lo) pairs (p_lo < p_hi) under dynamic_prob
// and returns results sorted with G1-passing points first, then lowest PIR,
// then lowest ResponseGapP50.
func GridSearch(
	baseCfg experiment.Config,
	baseline scorers.Summary,
	items []SampleItem,
	pHiGrid []float64,
	pLoGrid []float64,
) ([]GridPoint, error) {
	var results []GridPoint
	for _, pHi := range pHiGrid {
		for _, pLo := range pLoGrid {
			if pLo >= pHi || pLo < 0 || pHi > 1 {
				continue
			}
			cfg := baseCfg
			cfg.Endpoint.Arm = experiment.ArmDynamicProb
			cfg.Endpoint.PHi = pHi
			cfg.Endpoint.PLo = pLo

			var scores []scorers.FileScore
			for _, it := range items {
				res, err := replay.Run(cfg, it.PCM, replay.Options{
					ASREvents:        it.ASREvents,
					PredictorFactory: it.Predictor,
				})
				if err != nil {
					return nil, fmt.Errorf("grid(p_hi=%.2f,p_lo=%.2f) %s: %w", pHi, pLo, it.ID, err)
				}
				scores = append(scores, scorers.ScoreFile(scorers.Input{
					Ann:    it.Ann,
					Events: res.Events,
					WMinMs: float64(cfg.Endpoint.WMinMs),
					TIntMs: float64(cfg.Barge.TIntMs),
				}))
			}
			sum := scorers.Aggregate(scores)
			results = append(results, GridPoint{
				PHi:     pHi,
				PLo:     pLo,
				Summary: sum,
				Gate:    CompareG1(baseline, sum),
			})
		}
	}

	sort.Slice(results, func(i, j int) bool {
		a, b := results[i], results[j]
		if a.Gate.Passed != b.Gate.Passed {
			return a.Gate.Passed
		}
		ap, bp := valOrInf(a.Summary.PIR), valOrInf(b.Summary.PIR)
		if ap != bp {
			return ap < bp
		}
		return valOrInf(a.Summary.ResponseGapP50) < valOrInf(b.Summary.ResponseGapP50)
	})
	return results, nil
}

func valOrInf(p *float64) float64 {
	if p == nil {
		return math.Inf(1)
	}
	return *p
}
