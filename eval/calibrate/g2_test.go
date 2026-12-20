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
		// Multilingual substantive interruptions (EN, ZH, JA, ES, DE, FR)
		{name: "en_interrupt_wait", kind: dataset.SpanInterrupt, overlapMs: 360, asrText: "wait a second please", asrDelay: 130},
		{name: "zh_interrupt_correction", kind: dataset.SpanInterrupt, overlapMs: 520, asrText: "我要改到明天下午", asrDelay: 180},
		{name: "en_interrupt_correction", kind: dataset.SpanInterrupt, overlapMs: 560, asrText: "change it to Friday", asrDelay: 190},
		{name: "ja_interrupt_correction", kind: dataset.SpanInterrupt, overlapMs: 480, asrText: "ちょっと待ってください", asrDelay: 160},
		{name: "es_interrupt_correction", kind: dataset.SpanInterrupt, overlapMs: 500, asrText: "espera un momento por favor", asrDelay: 170},
		{name: "zh_interrupt_question", kind: dataset.SpanInterrupt, overlapMs: 360, asrText: "等一下？", asrDelay: 120},
		// Multilingual brief continuers / backchannels (EN, ZH, JA, DE, FR, ES)
		{name: "zh_bc_en", kind: dataset.SpanBackchannel, overlapMs: 260, asrText: "嗯", asrDelay: 160},
		{name: "zh_bc_haode", kind: dataset.SpanBackchannel, overlapMs: 280, asrText: "好的", asrDelay: 170},
		{name: "en_bc_uhhuh", kind: dataset.SpanBackchannel, overlapMs: 260, asrText: "uh-huh", asrDelay: 160},
		{name: "en_bc_yeah", kind: dataset.SpanBackchannel, overlapMs: 250, asrText: "yeah", asrDelay: 150},
		{name: "ja_bc_hai", kind: dataset.SpanBackchannel, overlapMs: 250, asrText: "はい", asrDelay: 150},
		{name: "de_bc_ja", kind: dataset.SpanBackchannel, overlapMs: 240, asrText: "ja", asrDelay: 150},
		// Non-speech noise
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
