package calibrate

import (
	"fmt"

	"github.com/sayhi-captain/voxflow/eval/scorers"
)

// G2Thresholds captures the Phase 2 G2 gate criteria (docs/phase2-barge-in-design.md).
type G2Thresholds struct {
	MinInterruptionRecall       float64
	MaxFBR                      float64
	MinFBRRelativeReduction     float64
	MaxTimeToStopP50Ms          float64
	MaxTimeToStopP95Ms          float64
	MinFalseInterruptResumeRate float64
}

// DefaultG2Thresholds returns the official G2 gate thresholds.
func DefaultG2Thresholds() G2Thresholds {
	return G2Thresholds{
		MinInterruptionRecall:       0.90,
		MaxFBR:                      0.10,
		MinFBRRelativeReduction:     0.60,
		MaxTimeToStopP50Ms:          200.0,
		MaxTimeToStopP95Ms:          300.0,
		MinFalseInterruptResumeRate: 0.85,
	}
}

// G2Report compares a two-stage barge-in arm against a VAD-only baseline.
type G2Report struct {
	VADOnly                 scorers.Summary `json:"vad_only"`
	TwoStage                scorers.Summary `json:"two_stage"`
	FBRRelativeReduction    *float64        `json:"fbr_relative_reduction,omitempty"`
	InterruptionRecallOK    bool            `json:"interruption_recall_ok"`
	FBROK                   bool            `json:"fbr_ok"`
	FBRRelativeReductionOK  bool            `json:"fbr_relative_reduction_ok"`
	TimeToStopP50OK         bool            `json:"time_to_stop_p50_ok"`
	TimeToStopP95OK         bool            `json:"time_to_stop_p95_ok"`
	FalseInterruptResumeOK  bool            `json:"false_interrupt_resume_ok"`
	Pass                    bool            `json:"pass"`
	Failures                []string        `json:"failures,omitempty"`
}

// CompareG2 evaluates twoStage against vadOnly using th (or DefaultG2Thresholds when zero).
func CompareG2(vadOnly, twoStage scorers.Summary, th G2Thresholds) G2Report {
	if th.MinInterruptionRecall == 0 && th.MaxFBR == 0 {
		th = DefaultG2Thresholds()
	}
	rep := G2Report{
		VADOnly:  vadOnly,
		TwoStage: twoStage,
	}

	if twoStage.InterruptionRecall != nil && *twoStage.InterruptionRecall >= th.MinInterruptionRecall {
		rep.InterruptionRecallOK = true
	} else {
		rep.Failures = append(rep.Failures, fmt.Sprintf("interruption_recall below %.0f%%", th.MinInterruptionRecall*100))
	}

	if twoStage.FBR != nil && *twoStage.FBR <= th.MaxFBR {
		rep.FBROK = true
	} else {
		rep.Failures = append(rep.Failures, fmt.Sprintf("false_barge_in_rate above %.0f%%", th.MaxFBR*100))
	}

	if vadOnly.FBR != nil && *vadOnly.FBR > 0 && twoStage.FBR != nil {
		rel := (*vadOnly.FBR - *twoStage.FBR) / *vadOnly.FBR
		rep.FBRRelativeReduction = &rel
		if rel >= th.MinFBRRelativeReduction {
			rep.FBRRelativeReductionOK = true
		} else {
			rep.Failures = append(rep.Failures, fmt.Sprintf("fbr_relative_reduction %.1f%% < %.0f%%", rel*100, th.MinFBRRelativeReduction*100))
		}
	} else if twoStage.FBR != nil && *twoStage.FBR == 0 {
		rep.FBRRelativeReductionOK = true
	} else {
		rep.Failures = append(rep.Failures, "fbr_relative_reduction unavailable")
	}

	if twoStage.TimeToStopP50 != nil && *twoStage.TimeToStopP50 <= th.MaxTimeToStopP50Ms {
		rep.TimeToStopP50OK = true
	} else {
		rep.Failures = append(rep.Failures, fmt.Sprintf("time_to_stop_p50 > %.0fms", th.MaxTimeToStopP50Ms))
	}

	if twoStage.TimeToStopP95 != nil && *twoStage.TimeToStopP95 <= th.MaxTimeToStopP95Ms {
		rep.TimeToStopP95OK = true
	} else {
		rep.Failures = append(rep.Failures, fmt.Sprintf("time_to_stop_p95 > %.0fms", th.MaxTimeToStopP95Ms))
	}

	if twoStage.FalseInterruptResumeRate != nil && *twoStage.FalseInterruptResumeRate >= th.MinFalseInterruptResumeRate {
		rep.FalseInterruptResumeOK = true
	} else if twoStage.PendingTotal == 0 && rep.FBROK {
		rep.FalseInterruptResumeOK = true
	} else {
		rep.Failures = append(rep.Failures, fmt.Sprintf("false_interrupt_resume_rate < %.0f%%", th.MinFalseInterruptResumeRate*100))
	}

	rep.Pass = rep.InterruptionRecallOK &&
		rep.FBROK &&
		rep.FBRRelativeReductionOK &&
		rep.TimeToStopP50OK &&
		rep.TimeToStopP95OK &&
		rep.FalseInterruptResumeOK
	return rep
}
