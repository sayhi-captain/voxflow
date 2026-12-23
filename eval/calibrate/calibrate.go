// Package calibrate evaluates the Phase 1 G1 gate (relative PIR reduction >= 50%
// vs the locked fixed-500 ms baseline and median Response Gap <= baseline + 100 ms).
package calibrate

import (
	"fmt"

	"github.com/sayhi-captain/voxflow/eval/scorers"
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
