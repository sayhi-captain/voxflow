package arbiter

import (
	"strings"
	"testing"

	"github.com/sayhi-captain/voxflow/internal/clock"
	"github.com/sayhi-captain/voxflow/internal/provider"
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

func TestBargeTwoStageEscapeMatcherImmediateInterrupt(t *testing.T) {
	cfg := DefaultBargeConfig()
	cfg.Strategy = BargeTwoStage
	cfg.EscapeMatcher = func(text string) bool {
		lower := strings.ToLower(text)
		for _, kw := range []string{"等一下", "停", "wait", "hold on", "actually"} {
			if strings.Contains(lower, kw) {
				return true
			}
		}
		return false
	}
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

func TestBargeClassifyLocalMultilingualAndCodeSwitching(t *testing.T) {
	// Brief continuers across EN, ZH, JA, DE, FR, ES, and ZH/EN code-switching
	backchannels := []string{
		"嗯 ok",
		"嗯ok",
		"对 right",
		"好的 got it",
		"明白 yeah",
		"ok 没问题",
		"yeah 知道了",
		"はい",
		"ja",
		"oui",
		"sí",
	}
	for _, txt := range backchannels {
		res := ClassifyLocal(txt, 320)
		if !res.IsBackchannel || res.Confidence < 0.85 {
			t.Fatalf("expected multilingual backchannel %q, got %+v", txt, res)
		}
	}

	// Sustained (>900 ms) phrase must not be filtered as backchannel.
	if res := ClassifyLocal("嗯 ok", 1100); res.IsBackchannel {
		t.Fatalf("expected long-duration mixed phrase not to be backchannel, got %+v", res)
	}

	// Active punctuation (? / !) signals floor-taking interruption in any language.
	for _, txt := range []string{"wait?", "为什么？", "stop!", "好的，got it!"} {
		res := ClassifyLocal(txt, 300)
		if res.IsBackchannel {
			t.Fatalf("expected punctuated interruption for %q, got %+v", txt, res)
		}
	}

	// Substantive multi-unit utterances across languages must interrupt.
	interruptions := []string{
		"等一下 check一下 order status",
		"不对 cancel that",
		"hold on 我换个地址",
		"wait一下 我看下订单",
		"ok 帮我查一下 order status",
		"好的 I want to reschedule",
		"我要改一下 shipping address",
		"ちょっと待ってください",
		"espera un momento por favor",
	}
	for _, txt := range interruptions {
		res := ClassifyLocal(txt, 450)
		if res.IsBackchannel {
			t.Fatalf("expected interruption for %q, got %+v", txt, res)
		}
	}
}

func TestBargeRecoversFromSoftOnsetEchoBlock(t *testing.T) {
	cfg := DefaultBargeConfig()
	cfg.Strategy = BargeTwoStage
	cfg.OnsetGateMs = 96
	b, err := NewBargeArbiter(cfg)
	if err != nil {
		t.Fatal(err)
	}
	b.OnAgentStart(msSamples(1000), true)

	// Initial 32 ms frame is soft (-45 dBFS, below -32 dBFS floor): blocked at SpeechStart.
	quiet := make([]int16, 512)
	for i := range quiet {
		quiet[i] = 180
	}
	b.OnMicBlock(quiet)
	if d := b.OnVAD(vad.Result{Event: vad.EventSpeechStart, EventTs: msSamples(2000), PtsSamples: msSamples(2000), Speaking: true}, true, false, msSamples(2032)); d.Action != BargeEchoSuspected {
		t.Fatalf("expected initial BargeEchoSuspected, got %+v", d)
	}

	// Next block rises to normal speech level (~ -18 dBFS): arbiter must recover
	// and arm the onset gate instead of ignoring the rest of the utterance.
	loud := make([]int16, 512)
	for i := range loud {
		loud[i] = 4000
	}
	b.OnMicBlock(loud)
	if d := b.OnVAD(vad.Result{Event: vad.EventNone, PtsSamples: msSamples(2032), Speaking: true}, true, false, msSamples(2064)); d.Action != BargeNone {
		t.Fatalf("expected BargeNone while onset gate warms up, got %+v", d)
	}
	if !b.AcceptingASR() {
		t.Fatal("expected AcceptingASR()=true once soft onset recovered")
	}
	if d := b.Tick(true, false, msSamples(2128)); d.Action != BargeEnterPending {
		t.Fatalf("expected BargeEnterPending after onset gate, got %+v", d)
	}
}

func TestBargeImmediateClassifyOnNonBackchannelPartial(t *testing.T) {
	newPending := func(t *testing.T) *BargeArbiter {
		t.Helper()
		cfg := DefaultBargeConfig()
		cfg.Strategy = BargeTwoStage
		b, err := NewBargeArbiter(cfg)
		if err != nil {
			t.Fatal(err)
		}
		b.OnAgentStart(msSamples(1000), true)
		b.OnVAD(vad.Result{Event: vad.EventSpeechStart, EventTs: msSamples(2000), Speaking: true}, true, false, msSamples(2032))
		if d := b.Tick(true, false, msSamples(2096)); d.Action != BargeEnterPending {
			t.Fatalf("expected BargeEnterPending, got %+v", d)
		}
		return b
	}

	// Brief single-unit partials must wait while user is speaking.
	for _, partial := range []string{"Okay", "got", "嗯", "はい", "ja"} {
		b := newPending(t)
		if d := b.OnASR(partial, false, false, true, msSamples(2200)); d.Action != BargeNone {
			t.Fatalf("expected BargeNone for brief single-unit partial %q, got %+v", partial, d)
		}
	}

	// Multi-unit, longer, or punctuated partials must trigger classification immediately.
	for _, partial := range []string{"Excuse me", "Actually", "请问一下", "我想改时间", "wait?"} {
		b := newPending(t)
		if d := b.OnASR(partial, false, false, true, msSamples(2200)); d.Action != BargeClassify {
			t.Fatalf("expected immediate BargeClassify for %q, got %+v", partial, d)
		}
	}
}

func TestBargeDoesNotResumeOnStaleBackchannelClassification(t *testing.T) {
	cfg := DefaultBargeConfig()
	cfg.Strategy = BargeTwoStage
	b, err := NewBargeArbiter(cfg)
	if err != nil {
		t.Fatal(err)
	}
	b.OnAgentStart(msSamples(1000), true)
	b.OnVAD(vad.Result{Event: vad.EventSpeechStart, EventTs: msSamples(2000), Speaking: true}, true, false, msSamples(2032))
	if d := b.Tick(true, false, msSamples(2096)); d.Action != BargeEnterPending {
		t.Fatalf("expected BargeEnterPending, got %+v", d)
	}
	// Initial partial "Okay" + speech end dispatches backchannel classification.
	b.OnASR("Okay", false, false, true, msSamples(2150))
	d := b.OnVAD(vad.Result{Event: vad.EventSpeechEnd, EventTs: msSamples(2200), Speaking: false}, false, true, msSamples(2200))
	if d.Action != BargeClassify || d.Text != "Okay" {
		t.Fatalf("expected BargeClassify(Okay), got %+v", d)
	}
	// While classifier is in flight, updated ASR arrives with substantive text.
	b.OnASR("Okay, actually check my order", false, false, true, msSamples(2220))
	// Stale backchannel result for "Okay" arrives -> must NOT resume, must re-classify!
	d2 := b.OnBackchannelResult(provider.BackchannelResult{IsBackchannel: true, Confidence: 0.93, IntentLabel: "backchannel"}, true, msSamples(2240))
	if d2.Action != BargeClassify || d2.Text != "Okay, actually check my order" {
		t.Fatalf("expected re-classify on updated text, got %+v", d2)
	}
	// Optional domain EscapeMatcher hook immediately triggers BargeInterrupt.
	cfgEsc := DefaultBargeConfig()
	cfgEsc.Strategy = BargeTwoStage
	cfgEsc.EscapeMatcher = func(text string) bool {
		return strings.Contains(strings.ToLower(text), "transfer")
	}
	bEsc, err := NewBargeArbiter(cfgEsc)
	if err != nil {
		t.Fatal(err)
	}
	bEsc.OnAgentStart(msSamples(1000), true)
	bEsc.OnVAD(vad.Result{Event: vad.EventSpeechStart, EventTs: msSamples(2000), Speaking: true}, true, false, msSamples(2032))
	if dEsc := bEsc.OnASR("transfer to agent", false, true, false, msSamples(2100)); dEsc.Action != BargeInterrupt || dEsc.Reason != "escape_keyword" {
		t.Fatalf("expected EscapeMatcher BargeInterrupt, got %+v", dEsc)
	}
}

func TestBargeDynamicallyTightensEchoGateAfterNoTextTimeoutAndRelaxesOnRealBarge(t *testing.T) {
	cfg := DefaultBargeConfig()
	cfg.Strategy = BargeTwoStage
	cfg.RequireTextForDLong = true
	cfg.OnsetGateMs = 96
	cfg.DVerifyMs = 450
	cfg.DLongMs = 700
	cfg.NoTextTimeoutMs = 1500
	b, err := NewBargeArbiter(cfg)
	if err != nil {
		t.Fatal(err)
	}

	// Simulate normal user speech peak (~ -18 dBFS, amplitude 4000) during Listening
	// so the adaptive ceiling preserves headroom for genuine user speech.
	userSpeech := make([]int16, 512)
	for i := range userSpeech {
		userSpeech[i] = 4000
	}
	for i := 0; i < 6; i++ {
		b.OnMicBlock(userSpeech)
	}

	// Speaker bleed (~ -27 dBFS, amplitude 1460) penetrates AEC during agent playback.
	bleed := make([]int16, 512)
	for i := range bleed {
		bleed[i] = 1460
	}
	b.OnAgentStart(msSamples(1000), true)
	b.OnMicBlock(bleed)
	b.OnVAD(vad.Result{Event: vad.EventSpeechStart, EventTs: msSamples(2000), Speaking: true}, true, false, msSamples(2032))
	if d := b.Tick(true, false, msSamples(2096)); d.Action != BargeEnterPending {
		t.Fatalf("expected initial BargeEnterPending before adaptation, got %+v", d)
	}
	// Continuous bleed produces zero ASR text -> no_text_timeout triggers dynamic tightening.
	if d := b.Tick(false, true, msSamples(3500)); d.Action != BargeResume || d.Reason != "no_text_timeout" {
		t.Fatalf("expected BargeResume(no_text_timeout), got %+v", d)
	}
	b.ResetPending()

	// Next playback: the exact same -27 dBFS speaker bleed must now be blocked by EchoGate.
	b.OnMicBlock(bleed)
	if d := b.OnVAD(vad.Result{Event: vad.EventSpeechStart, EventTs: msSamples(4000), Speaking: true}, true, false, msSamples(4032)); d.Action != BargeEchoSuspected || d.Reason != "below_energy_floor" {
		t.Fatalf("expected adapted EchoGate to block repeated -27 dBFS bleed, got %+v", d)
	}

	// Genuine loud user speech (~ -18 dBFS) must STILL break through (with extended onset gate 96+32=128ms).
	b.OnMicBlock(userSpeech)
	b.OnVAD(vad.Result{Event: vad.EventSpeechStart, EventTs: msSamples(5000), Speaking: true}, true, false, msSamples(5032))
	if d := b.Tick(true, false, msSamples(5096)); d.Action != BargeNone {
		t.Fatalf("expected extended onset gate (128ms) to still wait at 96ms, got %+v", d)
	}
	if d := b.Tick(true, false, msSamples(5128)); d.Action != BargeEnterPending {
		t.Fatalf("expected real user speech to enter pending at 128ms, got %+v", d)
	}
	// Confirmed real interruption relaxes adaptive boost smoothly.
	d := b.OnASR("Hold on, let me check that", true, false, true, msSamples(5300))
	if d.Action != BargeClassify {
		t.Fatalf("expected BargeClassify on real interruption, got %+v", d)
	}
	beforeBoost := b.echoFloorBoostDB
	res := ClassifyLocal(d.Text, d.SpeechMs)
	if d = b.OnBackchannelResult(res, true, msSamples(5320)); d.Action != BargeInterrupt {
		t.Fatalf("expected BargeInterrupt on real speech, got %+v", d)
	}
	if b.echoFloorBoostDB >= beforeBoost {
		t.Fatalf("expected echoFloorBoostDB to relax after real interruption: before=%.1f after=%.1f", beforeBoost, b.echoFloorBoostDB)
	}
}

func TestBargeEffectiveNoTextTimeoutTightensAndEchoDebugStats(t *testing.T) {
	cfg := DefaultBargeConfig()
	cfg.Strategy = BargeTwoStage
	cfg.RequireTextForDLong = true
	cfg.DLongMs = 700
	cfg.NoTextTimeoutMs = 1100
	b, err := NewBargeArbiter(cfg)
	if err != nil {
		t.Fatal(err)
	}
	if got := b.effectiveNoTextTimeoutSamples(); got != msSamples(1100) {
		t.Fatalf("base effectiveNoTextTimeoutSamples = %d, want %d", got, msSamples(1100))
	}

	b.falseBargeCount = 2
	if got := b.effectiveNoTextTimeoutSamples(); got != msSamples(800) {
		t.Fatalf("tightened timeout with 2 false barges = %d, want %d", got, msSamples(800))
	}

	b.falseBargeCount = 10
	if got := b.effectiveNoTextTimeoutSamples(); got != msSamples(700) {
		t.Fatalf("clamped timeout = %d, want d_long %d", got, msSamples(700))
	}

	micDB, refDB, effFloorDB := b.EchoDebugStats()
	if effFloorDB == 0 && micDB == 0 && refDB == 0 {
		t.Fatal("expected non-trivial EchoDebugStats floor value")
	}
}

func TestBargeLowEnergyEarlyResumeAndPendingPeakDB(t *testing.T) {
	cfg := DefaultBargeConfig()
	cfg.Strategy = BargeTwoStage
	cfg.RequireTextForDLong = true
	cfg.OnsetGateMs = 96
	cfg.DVerifyMs = 450
	cfg.DLongMs = 700
	cfg.NoTextTimeoutMs = 1100
	cfg.EchoEnergyFloorDB = -32.0
	b, err := NewBargeArbiter(cfg)
	if err != nil {
		t.Fatal(err)
	}
	b.OnAgentStart(msSamples(1000), true)

	// Transient spike (~ -18 dBFS) enters InterruptPending.
	loud := make([]int16, 512)
	for i := range loud {
		loud[i] = 4000
	}
	b.OnMicBlock(loud)
	b.OnVAD(vad.Result{Event: vad.EventSpeechStart, EventTs: msSamples(2000), Speaking: true}, true, false, msSamples(2032))
	if d := b.Tick(true, false, msSamples(2096)); d.Action != BargeEnterPending {
		t.Fatalf("expected BargeEnterPending, got %+v", d)
	}
	if peak := b.PendingPeakDB(); peak < -22.0 {
		t.Fatalf("expected PendingPeakDB around -18 dBFS, got %.1f", peak)
	}

	// Mic energy immediately drops below floor (~ -50 dBFS) while VAD stays stuck with zero text.
	quiet := make([]int16, 512)
	for i := range quiet {
		quiet[i] = 100
	}
	b.OnMicBlock(quiet)

	// Starts low-energy timer on first tick (2128 ms); must NOT resume yet at 2384 ms (256 ms elapsed).
	if d := b.Tick(false, true, msSamples(2128)); d.Action != BargeNone {
		t.Fatalf("expected BargeNone at low-energy start, got %+v", d)
	}
	if d := b.Tick(false, true, msSamples(2384)); d.Action != BargeNone {
		t.Fatalf("expected BargeNone before 288 ms low-energy window, got %+v", d)
	}
	// At 2416 ms (288 ms continuous sub-floor with zero text) -> early resume well before 1100 ms.
	beforeFloor := b.effectiveEchoFloorDB()
	d := b.Tick(false, true, msSamples(2416))
	if d.Action != BargeResume || d.Reason != "low_energy_timeout" {
		t.Fatalf("expected BargeResume(low_energy_timeout), got %+v", d)
	}
	if afterFloor := b.effectiveEchoFloorDB(); afterFloor <= beforeFloor {
		t.Fatalf("expected adaptive echo floor boost after low_energy_timeout: before=%.1f after=%.1f", beforeFloor, afterFloor)
	}
}

func TestBargePostSpeechSilenceWaitsForSlowASRInsteadOfLowEnergyResume(t *testing.T) {
	cfg := DefaultBargeConfig()
	cfg.Strategy = BargeTwoStage
	cfg.RequireTextForDLong = true
	cfg.OnsetGateMs = 96
	cfg.DVerifyMs = 450
	cfg.DLongMs = 700
	cfg.FalseInterruptResumeMs = 600
	cfg.NoTextTimeoutMs = 1100
	b, err := NewBargeArbiter(cfg)
	if err != nil {
		t.Fatal(err)
	}
	b.OnAgentStart(msSamples(1000), true)

	// Genuine 768 ms user command enters InterruptPending, then speech ends.
	speech := make([]int16, 512)
	for i := range speech {
		speech[i] = 4500
	}
	b.OnMicBlock(speech)
	b.OnVAD(vad.Result{Event: vad.EventSpeechStart, EventTs: msSamples(2000), Speaking: true}, true, false, msSamples(2032))
	if d := b.Tick(true, false, msSamples(2096)); d.Action != BargeEnterPending {
		t.Fatalf("expected BargeEnterPending, got %+v", d)
	}
	b.OnVAD(vad.Result{Event: vad.EventSpeechEnd, EventTs: msSamples(2768), Speaking: false}, false, true, msSamples(2768))

	// Post-speech silence is naturally below EchoEnergyFloorDB while slow ASR is still in flight.
	quiet := make([]int16, 512)
	for i := range quiet {
		quiet[i] = 80
	}
	b.OnMicBlock(quiet)
	beforeFloor := b.effectiveEchoFloorDB()

	// Must NOT resume at 288 ms or 600 ms after speech end; sustained (>= DLong) speech
	// holds the 1000 ms grace window for slow ASR transcripts.
	for _, tsMs := range []int64{2800, 3056, 3088, 3400, 3700} {
		if d := b.Tick(false, true, msSamples(tsMs)); d.Action != BargeNone {
			t.Fatalf("at %d ms expected BargeNone waiting for slow ASR, got %+v", tsMs, d)
		}
	}
	if got := b.effectiveEchoFloorDB(); got != beforeFloor {
		t.Fatalf("echo floor must not tighten while waiting for slow ASR: before=%.1f got=%.1f", beforeFloor, got)
	}

	// Only after the 1000 ms post-speech grace window (2768 + 1000 = 3768 ms) should it resume.
	d := b.Tick(false, true, msSamples(3768))
	if d.Action != BargeResume || d.Reason != "false_interrupt_timeout" {
		t.Fatalf("expected BargeResume(false_interrupt_timeout) at 3768 ms, got %+v", d)
	}
}
