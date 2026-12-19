package calibrate

import (
	"math"
	"testing"

	"github.com/sayhi-captain/voxflow/eval/dataset"
	"github.com/sayhi-captain/voxflow/eval/scorers"
	"github.com/sayhi-captain/voxflow/internal/arbiter"
	"github.com/sayhi-captain/voxflow/internal/audio"
	"github.com/sayhi-captain/voxflow/internal/experiment"
	"github.com/sayhi-captain/voxflow/internal/replay"
)

type duplexCase struct {
	name      string
	kind      string
	overlapMs int
	asrText   string
	asrDelay  int
}

func synthTone(samples []int16, startMs, durMs int, amp float64) {
	start := startMs * audio.SampleRate / 1000
	end := (startMs + durMs) * audio.SampleRate / 1000
	if end > len(samples) {
		end = len(samples)
	}
	for i := start; i < end; i++ {
		samples[i] = int16(amp * 32767.0 * math.Sin(2*math.Pi*440.0*float64(i)/float64(audio.SampleRate)))
	}
}

func runDuplexSuite(t *testing.T, strategy string, cases []duplexCase) scorers.Summary {
	t.Helper()
	cfg := experiment.Default()
	cfg.Providers.MockReplyDurationMs = 3000

	bargeCfg := arbiter.DefaultBargeConfig()
	bargeCfg.Strategy = strategy
	bargeCfg.OnsetGateMs = 96
	bargeCfg.DVerifyMs = 450
	bargeCfg.DLongMs = 700
	bargeCfg.FalseInterruptResumeMs = 500
	bargeCfg.BoundaryStartMs = 300
	bargeCfg.AECWarmupMs = 0

	var fileScores []scorers.FileScore
	for _, tc := range cases {
		pcm := make([]int16, 6*audio.SampleRate)
		synthTone(pcm, 200, 500, 0.35)
		overlapStart := 2200
		synthTone(pcm, overlapStart, tc.overlapMs, 0.35)

		asrEvents := []replay.ASREvent{
			{AtMs: 650, Text: "Please explain my plan details", Final: true},
		}
		if tc.asrText != "" {
			asrEvents = append(asrEvents, replay.ASREvent{
				AtMs:  int64(overlapStart + tc.asrDelay),
				Text:  tc.asrText,
				Final: true,
			})
		}

		res, err := replay.Run(cfg, pcm, replay.Options{
			ASREvents: asrEvents,
			BargeCfg:  bargeCfg,
			TailMs:    1500,
		})
		if err != nil {
			t.Fatalf("%s (%s): %v", tc.name, strategy, err)
		}

		ann := &dataset.Annotation{
			Spans: []dataset.Span{
				{Type: tc.kind, StartMs: int64(overlapStart), EndMs: int64(overlapStart + tc.overlapMs)},
			},
		}
		fs := scorers.ScoreFile(scorers.Input{
			Ann:    ann,
			Events: res.Events,
			WMinMs: float64(cfg.Endpoint.WMinMs),
			TIntMs: 1000,
		})
		fileScores = append(fileScores, fs)
	}
	return scorers.Aggregate(fileScores)
}

func TestDuplexG2GateComparison(t *testing.T) {
	cases := []duplexCase{
		{name: "zh_escape_wait", kind: dataset.SpanInterrupt, overlapMs: 320, asrText: "等一下", asrDelay: 120},
		{name: "zh_escape_wrong", kind: dataset.SpanInterrupt, overlapMs: 360, asrText: "不对", asrDelay: 130},
		{name: "en_escape_stop", kind: dataset.SpanInterrupt, overlapMs: 300, asrText: "stop", asrDelay: 110},
		{name: "en_escape_wait", kind: dataset.SpanInterrupt, overlapMs: 320, asrText: "wait a second", asrDelay: 130},
		{name: "zh_correction", kind: dataset.SpanInterrupt, overlapMs: 520, asrText: "我要改到明天下午", asrDelay: 180},
		{name: "en_correction", kind: dataset.SpanInterrupt, overlapMs: 560, asrText: "change it to Friday", asrDelay: 190},
		{name: "zh_bc_en", kind: dataset.SpanBackchannel, overlapMs: 260, asrText: "嗯", asrDelay: 160},
		{name: "zh_bc_haode", kind: dataset.SpanBackchannel, overlapMs: 280, asrText: "好的", asrDelay: 170},
		{name: "zh_bc_dui", kind: dataset.SpanBackchannel, overlapMs: 240, asrText: "对", asrDelay: 150},
		{name: "en_bc_uhhuh", kind: dataset.SpanBackchannel, overlapMs: 260, asrText: "uh-huh", asrDelay: 160},
		{name: "en_bc_yeah", kind: dataset.SpanBackchannel, overlapMs: 250, asrText: "yeah", asrDelay: 150},
		{name: "en_bc_okay", kind: dataset.SpanBackchannel, overlapMs: 270, asrText: "okay", asrDelay: 160},
		{name: "noise_cough", kind: dataset.SpanNoise, overlapMs: 220, asrText: "", asrDelay: 0},
		{name: "noise_bump", kind: dataset.SpanNoise, overlapMs: 200, asrText: "", asrDelay: 0},
	}

	vadOnly := runDuplexSuite(t, arbiter.BargeVADOnly, cases)
	twoStage := runDuplexSuite(t, arbiter.BargeTwoStage, cases)
	rep := CompareG2(vadOnly, twoStage, DefaultG2Thresholds())

	t.Logf("VAD-only:  recall=%.2f fbr=%.2f p50=%.1fms p95=%.1fms",
		deref(vadOnly.InterruptionRecall), deref(vadOnly.FBR), deref(vadOnly.TimeToStopP50), deref(vadOnly.TimeToStopP95))
	t.Logf("Two-stage: recall=%.2f fbr=%.2f rel_red=%.2f p50=%.1fms p95=%.1fms resume=%.2f pass=%v failures=%v",
		deref(twoStage.InterruptionRecall), deref(twoStage.FBR), deref(rep.FBRRelativeReduction),
		deref(twoStage.TimeToStopP50), deref(twoStage.TimeToStopP95),
		deref(twoStage.FalseInterruptResumeRate), rep.Pass, rep.Failures)

	if !rep.Pass {
		t.Fatalf("G2 gate failed: %v", rep.Failures)
	}
}

func deref(p *float64) float64 {
	if p == nil {
		return -1
	}
	return *p
}
