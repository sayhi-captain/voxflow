package arbiter

import (
	"testing"

	"github.com/sayhi-captain/voxflow/internal/clock"
	"github.com/sayhi-captain/voxflow/internal/vad"
)

func msSamples(ms int64) int64 { return clock.MsToSamples(ms) }

func TestBargeVADOnlyInterruptsAtOnsetGate(t *testing.T) {
	cfg := DefaultBargeConfig()
	cfg.Strategy = BargeVADOnly
	cfg.OnsetGateMs = 96
	b, err := NewBargeArbiter(cfg)
	if err != nil {
		t.Fatal(err)
	}
	b.OnAgentStart(msSamples(1000), true)

	// SpeechStart at 1500 ms -> below 96 ms onset gate
	d := b.OnVAD(vad.Result{Event: vad.EventSpeechStart, EventTs: msSamples(1500), Speaking: true}, true, false, msSamples(1532))
	if d.Action != BargeNone {
		t.Fatalf("expected BargeNone before onset gate, got %v", d.Action)
	}
	// At 1596 ms -> reaches 96 ms onset gate -> immediate interrupt
	d = b.Tick(true, false, msSamples(1596))
	if d.Action != BargeInterrupt || d.Reason != "vad_only" {
		t.Fatalf("expected BargeInterrupt(vad_only), got %+v", d)
	}
}

func TestBargeTwoStageBackchannelResumes(t *testing.T) {
	cfg := DefaultBargeConfig()
	cfg.Strategy = BargeTwoStage
	b, err := NewBargeArbiter(cfg)
	if err != nil {
		t.Fatal(err)
	}
	b.OnAgentStart(msSamples(1000), true)

	// Onset at 2000 ms (past 500 ms start boundary)
	b.OnVAD(vad.Result{Event: vad.EventSpeechStart, EventTs: msSamples(2000), Speaking: true}, true, false, msSamples(2032))
	d := b.Tick(true, false, msSamples(2096))
	if d.Action != BargeEnterPending {
		t.Fatalf("expected BargeEnterPending, got %+v", d)
	}

	// User finishes short backchannel "嗯嗯" -> EventSpeechEnd then ASR
	b.OnVAD(vad.Result{Event: vad.EventSpeechEnd, EventTs: msSamples(2200), Speaking: false}, false, true, msSamples(2210))
	d = b.OnASR("嗯嗯", true, false, true, msSamples(2220))
	if d.Action != BargeClassify {
		t.Fatalf("expected BargeClassify, got %+v", d)
	}

	// ClassifyLocal returns backchannel with high confidence after SpeechEnd -> BargeResume
	res := ClassifyLocal(d.Text, d.SpeechMs)
	d = b.OnBackchannelResult(res, true, msSamples(2240))
	if d.Action != BargeResume || d.Reason != "backchannel_filtered" {
		t.Fatalf("expected BargeResume(backchannel_filtered), got %+v", d)
	}
}

func TestBargeTwoStageOkayPrefixContinuesToInterrupt(t *testing.T) {
	cfg := DefaultBargeConfig()
	cfg.Strategy = BargeTwoStage
	b, err := NewBargeArbiter(cfg)
	if err != nil {
		t.Fatal(err)
	}
	b.OnAgentStart(msSamples(1000), true)

	// User starts speaking "Okay, let's talk about driving."
	b.OnVAD(vad.Result{Event: vad.EventSpeechStart, EventTs: msSamples(2000), Speaking: true}, true, false, msSamples(2032))
	if d := b.Tick(true, false, msSamples(2096)); d.Action != BargeEnterPending {
		t.Fatalf("expected BargeEnterPending, got %+v", d)
	}

	// Interim single-token "Okay" while still speaking must not trigger premature classify.
	if d := b.OnASR("Okay", false, false, true, msSamples(2260)); d.Action != BargeNone {
		t.Fatalf("expected BargeNone on interim 'Okay' while speaking, got %+v", d)
	}

	// Even if ASR finalizes "Okay." while user is still speaking, never resume mid-utterance.
	d := b.OnASR("Okay.", true, false, true, msSamples(2400))
	if d.Action != BargeClassify {
		t.Fatalf("expected BargeClassify on final 'Okay.', got %+v", d)
	}
	res := ClassifyLocal(d.Text, d.SpeechMs)
	if d = b.OnBackchannelResult(res, true, msSamples(2420)); d.Action != BargeNone {
		t.Fatalf("expected BargeNone (stay ducked) while user still speaking, got %+v", d)
	}

	// Continuation arrives -> classifies as interruption and interrupts immediately.
	d = b.OnASR("Okay. Let's talk about driving", false, false, true, msSamples(2520))
	if d.Action != BargeClassify {
		t.Fatalf("expected BargeClassify on continuation, got %+v", d)
	}
	res = ClassifyLocal(d.Text, d.SpeechMs)
	d = b.OnBackchannelResult(res, true, msSamples(2540))
	if d.Action != BargeInterrupt || d.Reason != "classifier_interrupt" {
		t.Fatalf("expected BargeInterrupt(classifier_interrupt), got %+v", d)
	}
}

func TestBargeClassifyLocalRecognizesMhmm(t *testing.T) {
	for _, txt := range []string{"Mhmm.", "mmhmm", "uhhuh"} {
		res := ClassifyLocal(txt, 350)
		if !res.IsBackchannel || res.Confidence < 0.85 {
			t.Fatalf("expected %q to be high-confidence backchannel, got %+v", txt, res)
		}
	}
}

func TestBargeTwoStageEscapeKeywordImmediateInterrupt(t *testing.T) {
	cfg := DefaultBargeConfig()
	cfg.Strategy = BargeTwoStage
	b, err := NewBargeArbiter(cfg)
	if err != nil {
		t.Fatal(err)
	}
	b.OnAgentStart(msSamples(1000), true)

	for _, kw := range []string{"等一下", "停", "wait a second", "Hold on!", "actually no"} {
		d := b.OnASR(kw, false, false, true, msSamples(2120))
		if d.Action != BargeInterrupt || d.Reason != "escape_keyword" {
			t.Fatalf("keyword %q: expected BargeInterrupt(escape_keyword), got %+v", kw, d)
		}
	}
}

func TestBargeTwoStageSustainedSpeechHitsDLong(t *testing.T) {
	cfg := DefaultBargeConfig()
	cfg.Strategy = BargeTwoStage
	cfg.DVerifyMs = 450
	cfg.DLongMs = 700
	b, err := NewBargeArbiter(cfg)
	if err != nil {
		t.Fatal(err)
	}
	b.OnAgentStart(msSamples(1000), true)
	b.OnVAD(vad.Result{Event: vad.EventSpeechStart, EventTs: msSamples(2000), Speaking: true}, true, false, msSamples(2032))
	if d := b.Tick(true, false, msSamples(2096)); d.Action != BargeEnterPending {
		t.Fatalf("expected BargeEnterPending, got %+v", d)
	}
	if d := b.Tick(false, true, msSamples(2450)); d.Action != BargeClassify {
		t.Fatalf("expected BargeClassify at DVerify, got %+v", d)
	}
	if d := b.Tick(false, true, msSamples(2700)); d.Action != BargeInterrupt || d.Reason != "d_long" {
		t.Fatalf("expected BargeInterrupt(d_long) at DLong, got %+v", d)
	}
}

func TestBargeFalseInterruptTimeoutResumes(t *testing.T) {
	cfg := DefaultBargeConfig()
	cfg.Strategy = BargeTwoStage
	cfg.FalseInterruptResumeMs = 600
	b, err := NewBargeArbiter(cfg)
	if err != nil {
		t.Fatal(err)
	}
	b.OnAgentStart(msSamples(1000), true)
	b.OnVAD(vad.Result{Event: vad.EventSpeechStart, EventTs: msSamples(2000), Speaking: true}, true, false, msSamples(2032))
	b.Tick(true, false, msSamples(2096))
	// Cough ends at 2180 ms with no ASR text
	b.OnVAD(vad.Result{Event: vad.EventSpeechEnd, EventTs: msSamples(2180), Speaking: false}, false, true, msSamples(2244))
	if d := b.Tick(false, true, msSamples(2700)); d.Action != BargeNone {
		t.Fatalf("expected BargeNone before timeout, got %+v", d)
	}
	if d := b.Tick(false, true, msSamples(2780)); d.Action != BargeResume || d.Reason != "false_interrupt_timeout" {
		t.Fatalf("expected BargeResume(false_interrupt_timeout), got %+v", d)
	}
}

func TestEchoGateBlocksWarmupAndLowEnergy(t *testing.T) {
	cfg := DefaultBargeConfig()
	cfg.Strategy = BargeTwoStage
	cfg.AECWarmupMs = 1500
	b, err := NewBargeArbiter(cfg)
	if err != nil {
		t.Fatal(err)
	}
	b.OnSessionStart(0)
	b.OnAgentStart(msSamples(500), true)
	d := b.OnVAD(vad.Result{Event: vad.EventSpeechStart, EventTs: msSamples(800), Speaking: true}, true, false, msSamples(832))
	if d.Action != BargeEchoSuspected || d.Reason != "aec_warmup" {
		t.Fatalf("expected BargeEchoSuspected(aec_warmup), got %+v", d)
	}
}

func TestBargeIgnoresStaleASRWithoutActiveOnset(t *testing.T) {
	cfg := DefaultBargeConfig()
	cfg.Strategy = BargeTwoStage
	b, err := NewBargeArbiter(cfg)
	if err != nil {
		t.Fatal(err)
	}
	b.OnAgentStart(msSamples(1000), true)

	// Stale trailing "No." from prior turn arrives while Speaking with no VAD onset.
	d := b.OnASR("No.", true, true, false, msSamples(1200))
	if d.Action != BargeNone {
		t.Fatalf("expected stale ASR without onset to be ignored, got %+v", d)
	}
}

func TestBargeEmptyTextShortVocalDoesNotHardInterrupt(t *testing.T) {
	cfg := DefaultBargeConfig()
	cfg.Strategy = BargeTwoStage
	cfg.DVerifyMs = 450
	cfg.FalseInterruptResumeMs = 600
	b, err := NewBargeArbiter(cfg)
	if err != nil {
		t.Fatal(err)
	}
	b.OnAgentStart(msSamples(1000), true)
	b.OnVAD(vad.Result{Event: vad.EventSpeechStart, EventTs: msSamples(2000), Speaking: true}, true, false, msSamples(2032))
	b.Tick(true, false, msSamples(2096))

	// At DVerify (450 ms), ASR text is still empty; classifier returns short_vocal (0.65 < 0.75).
	d := b.Tick(false, true, msSamples(2450))
	if d.Action != BargeClassify {
		t.Fatalf("expected BargeClassify at DVerify, got %+v", d)
	}
	res := ClassifyLocal("", d.SpeechMs)
	d = b.OnBackchannelResult(res, true, msSamples(2460))
	if d.Action != BargeNone {
		t.Fatalf("expected BargeNone for empty-text short_vocal, got %+v", d)
	}

	// Ambient noise ends at 2512 ms with no ASR text -> resumes after FalseInterruptResumeMs.
	b.OnVAD(vad.Result{Event: vad.EventSpeechEnd, EventTs: msSamples(2512), Speaking: false}, false, true, msSamples(2544))
	d = b.Tick(false, true, msSamples(3112))
	if d.Action != BargeResume || d.Reason != "false_interrupt_timeout" {
		t.Fatalf("expected BargeResume(false_interrupt_timeout), got %+v", d)
	}
}

func TestEchoGateBlocksQuietAmbientNoiseAtOnsetGate(t *testing.T) {
	cfg := DefaultBargeConfig()
	cfg.Strategy = BargeTwoStage
	cfg.EchoEnergyFloorDB = -38.0
	b, err := NewBargeArbiter(cfg)
	if err != nil {
		t.Fatal(err)
	}
	b.OnAgentStart(msSamples(1000), true)

	// Transient loud click triggers SpeechStart...
	loud := make([]int16, 512)
	for i := range loud {
		loud[i] = 4000
	}
	b.OnMicBlock(loud)
	b.OnVAD(vad.Result{Event: vad.EventSpeechStart, EventTs: msSamples(2000), Speaking: true}, true, false, msSamples(2032))

	// ...followed by quiet ambient noise (-45 dBFS) at onset gate expiry.
	quiet := make([]int16, 512)
	for i := range quiet {
		quiet[i] = 180
	}
	b.OnMicBlock(quiet)
	d := b.Tick(true, false, msSamples(2096))
	if d.Action != BargeEchoSuspected || d.Reason != "below_energy_floor" {
		t.Fatalf("expected BargeEchoSuspected(below_energy_floor), got %+v", d)
	}
}

func TestBargeRequireTextPreventsNoiseDLongAndResumesOnNoTextTimeout(t *testing.T) {
	cfg := DefaultBargeConfig()
	cfg.Strategy = BargeTwoStage
	cfg.RequireTextForDLong = true
	cfg.DVerifyMs = 450
	cfg.DLongMs = 700
	cfg.NoTextTimeoutMs = 1500
	b, err := NewBargeArbiter(cfg)
	if err != nil {
		t.Fatal(err)
	}
	b.OnAgentStart(msSamples(1000), true)

	// Continuous ambient noise triggers SpeechStart with zero ASR text.
	b.OnVAD(vad.Result{Event: vad.EventSpeechStart, EventTs: msSamples(2000), Speaking: true}, true, false, msSamples(2032))
	if d := b.Tick(true, false, msSamples(2096)); d.Action != BargeEnterPending {
		t.Fatalf("expected BargeEnterPending, got %+v", d)
	}
	// Past DLongMs (700ms) with empty text must NOT hard-interrupt.
	if d := b.Tick(false, true, msSamples(2750)); d.Action != BargeNone && d.Action != BargeClassify {
		t.Fatalf("expected no hard interrupt on zero-text noise at DLong, got %+v", d)
	}
	// Past NoTextTimeoutMs (1500ms) with still zero text -> resumes cleanly.
	if d := b.Tick(false, true, msSamples(3500)); d.Action != BargeResume || d.Reason != "no_text_timeout" {
		t.Fatalf("expected BargeResume(no_text_timeout), got %+v", d)
	}
}

func TestEchoGateAdaptsNoiseFloorOnline(t *testing.T) {
	cfg := DefaultBargeConfig()
	cfg.Strategy = BargeTwoStage
	b, err := NewBargeArbiter(cfg)
	if err != nil {
		t.Fatal(err)
	}

	// Loud user speech during Listening (~ -20 dBFS, amplitude 3277) must NEVER
	// pollute the noise floor or block subsequent barge-in at -26 dBFS.
	loudSpeech := make([]int16, 512)
	for i := range loudSpeech {
		loudSpeech[i] = 3277
	}
	for i := 0; i < 20; i++ {
		b.OnMicBlock(loudSpeech)
	}
	b.OnAgentStart(msSamples(1000), true)
	normalBarge := make([]int16, 512)
	for i := range normalBarge {
		normalBarge[i] = 1640 // ~ -26 dBFS
	}
	b.OnMicBlock(normalBarge)
	d := b.OnVAD(vad.Result{Event: vad.EventSpeechStart, EventTs: msSamples(2000), Speaking: true}, true, false, msSamples(2032))
	if d.Action == BargeEchoSuspected {
		t.Fatalf("user speech polluted noise floor and blocked -26 dBFS barge-in: %+v", d)
	}

	// Quiet headset background (~ -55 dBFS, amplitude 58) relaxes floor so
	// soft-spoken barge-in (~ -35 dBFS, amplitude 580) is not falsely blocked.
	b2, err := NewBargeArbiter(cfg)
	if err != nil {
		t.Fatal(err)
	}
	quietBg := make([]int16, 512)
	for i := range quietBg {
		quietBg[i] = 58
	}
	for i := 0; i < 15; i++ {
		b2.OnMicBlock(quietBg)
	}
	b2.OnAgentStart(msSamples(1000), true)
	softSpeech := make([]int16, 512)
	for i := range softSpeech {
		softSpeech[i] = 580 // ~ -35 dBFS
	}
	b2.OnMicBlock(softSpeech)
	if d2 := b2.OnVAD(vad.Result{Event: vad.EventSpeechStart, EventTs: msSamples(2000), Speaking: true}, true, false, msSamples(2032)); d2.Action == BargeEchoSuspected {
		t.Fatalf("expected relaxed quiet-mic floor to allow -35 dBFS speech, got %+v", d2)
	}
}

func TestBargeClassifyLocalCodeSwitching(t *testing.T) {
	backchannels := []string{
		"嗯 ok",
		"嗯ok",
		"对 right",
		"好的 got it",
		"好的，got it!",
		"明白 yeah",
		"ok 没问题",
		"yeah 知道了",
		"收到 alright",
	}
	for _, txt := range backchannels {
		res := ClassifyLocal(txt, 320)
		if !res.IsBackchannel || res.Confidence < 0.85 {
			t.Fatalf("expected code-switching backchannel %q, got %+v", txt, res)
		}
	}

	// Sustained (>900 ms) mixed backchannel must not be filtered as high-confidence backchannel.
	if res := ClassifyLocal("嗯 ok", 1100); res.IsBackchannel {
		t.Fatalf("expected long-duration mixed phrase not to be backchannel, got %+v", res)
	}

	// Embedded escape keywords in mixed ZH/EN utterances must immediately interrupt.
	escapes := []string{
		"等一下 check一下 order status",
		"不对 cancel that",
		"hold on 我换个地址",
		"wait一下 我看下订单",
		"嗯 wait a second",
		"好的，但是等一下",
	}
	for _, txt := range escapes {
		if !IsEscapeKeyword(txt) {
			t.Fatalf("expected IsEscapeKeyword(%q) = true", txt)
		}
		res := ClassifyLocal(txt, 300)
		if res.IsBackchannel || res.IntentLabel != "escape_keyword" {
			t.Fatalf("expected escape_keyword interruption for %q, got %+v", txt, res)
		}
	}

	// Substantive mixed ZH/EN interruptions must not be misclassified as backchannels.
	interruptions := []string{
		"ok 帮我查一下 order status",
		"好的 I want to reschedule",
		"我要改一下 shipping address",
	}
	for _, txt := range interruptions {
		res := ClassifyLocal(txt, 450)
		if res.IsBackchannel {
			t.Fatalf("expected interruption for %q, got %+v", txt, res)
		}
	}
}
