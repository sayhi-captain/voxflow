package calibrate

import (
	"strings"
	"testing"
	"unicode/utf8"

	"github.com/sayhi-captain/voxflow/eval/dataset"
	"github.com/sayhi-captain/voxflow/internal/arbiter"
	"github.com/sayhi-captain/voxflow/internal/chunker"
)

// TestDuplexG2CodeSwitchingGate runs a deterministic virtual-clock full-duplex
// evaluation covering Chinese and ZH-EN code-switching interruptions, embedded
// escape keywords, mixed backchannels, and non-speech noise, asserting all G2
// gate thresholds (Recall >= 90%, FBR <= 10%, FBR rel. reduction >= 60%,
// Time-to-Stop P50 <= 200 ms / P95 <= 300 ms, False-Interrupt Resume >= 85%).
func TestDuplexG2CodeSwitchingGate(t *testing.T) {
	cases := []duplexCase{
		// Code-switching escape-keyword interruptions
		{name: "cs_escape_zh_wait_en_order", kind: dataset.SpanInterrupt, overlapMs: 360, asrText: "等一下 check一下 order status", asrDelay: 120},
		{name: "cs_escape_zh_wrong_en_cancel", kind: dataset.SpanInterrupt, overlapMs: 340, asrText: "不对 cancel that", asrDelay: 120},
		{name: "cs_escape_en_holdon_zh_addr", kind: dataset.SpanInterrupt, overlapMs: 360, asrText: "hold on 我换个地址", asrDelay: 130},
		{name: "cs_escape_en_wait_nospace_zh", kind: dataset.SpanInterrupt, overlapMs: 340, asrText: "wait一下 我看下订单", asrDelay: 120},
		{name: "cs_escape_zh_stop_en_please", kind: dataset.SpanInterrupt, overlapMs: 320, asrText: "停一下 please stop", asrDelay: 110},
		{name: "cs_escape_en_actually_zh", kind: dataset.SpanInterrupt, overlapMs: 380, asrText: "actually 我想改到明天", asrDelay: 130},

		// Substantive ZH & ZH-EN code-switching interruptions (no escape keyword)
		{name: "cs_interrupt_tracking", kind: dataset.SpanInterrupt, overlapMs: 520, asrText: "我要查一下那个 tracking number", asrDelay: 170},
		{name: "cs_interrupt_delivery", kind: dataset.SpanInterrupt, overlapMs: 540, asrText: "帮我改一下 delivery time 到周五", asrDelay: 180},
		{name: "cs_interrupt_email", kind: dataset.SpanInterrupt, overlapMs: 520, asrText: "能不能发个 confirmation email 给我", asrDelay: 170},
		{name: "cs_interrupt_upgrade", kind: dataset.SpanInterrupt, overlapMs: 500, asrText: "我想把套餐升级到 pro plan", asrDelay: 180},

		// Code-switching backchannels
		{name: "cs_bc_en_ok", kind: dataset.SpanBackchannel, overlapMs: 260, asrText: "嗯 ok", asrDelay: 160},
		{name: "cs_bc_dui_right", kind: dataset.SpanBackchannel, overlapMs: 260, asrText: "对 right", asrDelay: 160},
		{name: "cs_bc_haode_gotit", kind: dataset.SpanBackchannel, overlapMs: 280, asrText: "好的 got it", asrDelay: 170},
		{name: "cs_bc_mingbai_yeah", kind: dataset.SpanBackchannel, overlapMs: 270, asrText: "明白 yeah", asrDelay: 160},
		{name: "cs_bc_enen_alright", kind: dataset.SpanBackchannel, overlapMs: 280, asrText: "嗯嗯 alright", asrDelay: 170},
		{name: "cs_bc_ok_meiwenti", kind: dataset.SpanBackchannel, overlapMs: 270, asrText: "ok 没问题", asrDelay: 160},
		{name: "cs_bc_yeah_zhidaole", kind: dataset.SpanBackchannel, overlapMs: 280, asrText: "yeah 知道了", asrDelay: 170},
		{name: "cs_bc_nospace_enok", kind: dataset.SpanBackchannel, overlapMs: 250, asrText: "嗯ok", asrDelay: 150},

		// Pure ZH backchannels & non-speech noise
		{name: "zh_bc_enen", kind: dataset.SpanBackchannel, overlapMs: 250, asrText: "嗯嗯", asrDelay: 150},
		{name: "zh_bc_haode", kind: dataset.SpanBackchannel, overlapMs: 260, asrText: "好的", asrDelay: 160},
		{name: "noise_cough", kind: dataset.SpanNoise, overlapMs: 210, asrText: "", asrDelay: 0},
		{name: "noise_keyboard", kind: dataset.SpanNoise, overlapMs: 200, asrText: "", asrDelay: 0},
	}

	vadOnly := runDuplexSuite(t, arbiter.BargeVADOnly, cases)
	twoStage := runDuplexSuite(t, arbiter.BargeTwoStage, cases)
	rep := CompareG2(vadOnly, twoStage, DefaultG2Thresholds())

	t.Logf("CodeSwitch VAD-only:  recall=%.2f fbr=%.2f p50=%.1fms p95=%.1fms",
		deref(vadOnly.InterruptionRecall), deref(vadOnly.FBR), deref(vadOnly.TimeToStopP50), deref(vadOnly.TimeToStopP95))
	t.Logf("CodeSwitch Two-stage: recall=%.2f fbr=%.2f rel_red=%.2f p50=%.1fms p95=%.1fms resume=%.2f pass=%v failures=%v",
		deref(twoStage.InterruptionRecall), deref(twoStage.FBR), deref(rep.FBRRelativeReduction),
		deref(twoStage.TimeToStopP50), deref(twoStage.TimeToStopP95),
		deref(twoStage.FalseInterruptResumeRate), rep.Pass, rep.Failures)

	if !rep.Pass {
		t.Fatalf("Code-switching G2 gate failed: %v", rep.Failures)
	}
}

// TestCodeSwitchingEscapeKeywordsFastStop verifies that escape keywords embedded
// in mixed ZH/EN utterances (including backchannel-prefixed or no-space forms)
// trigger immediate Stage-2 fast-path interruption with 100% recall and <=200 ms P95.
func TestCodeSwitchingEscapeKeywordsFastStop(t *testing.T) {
	cases := []duplexCase{
		{name: "zh_prefix_escape", kind: dataset.SpanInterrupt, overlapMs: 320, asrText: "等一下 check一下 order status", asrDelay: 110},
		{name: "mixed_cancel", kind: dataset.SpanInterrupt, overlapMs: 300, asrText: "不对 cancel that", asrDelay: 110},
		{name: "en_prefix_escape", kind: dataset.SpanInterrupt, overlapMs: 320, asrText: "hold on 我换个地址", asrDelay: 120},
		{name: "nospace_en_zh", kind: dataset.SpanInterrupt, overlapMs: 320, asrText: "wait一下 我看下订单", asrDelay: 110},
		{name: "bc_prefixed_escape", kind: dataset.SpanInterrupt, overlapMs: 340, asrText: "好的但是等一下", asrDelay: 120},
		{name: "en_bc_zh_escape", kind: dataset.SpanInterrupt, overlapMs: 320, asrText: "yeah 不对 不是这个", asrDelay: 120},
	}

	sum := runDuplexSuite(t, arbiter.BargeTwoStage, cases)
	recall := deref(sum.InterruptionRecall)
	p50 := deref(sum.TimeToStopP50)
	p95 := deref(sum.TimeToStopP95)

	t.Logf("Escape fast-stop: recall=%.2f p50=%.1fms p95=%.1fms", recall, p50, p95)

	if recall < 1.0 {
		t.Fatalf("expected 100%% recall on embedded escape keywords, got %.2f", recall)
	}
	if p95 > 200.0 {
		t.Fatalf("expected escape-keyword Time-to-Stop P95 <= 200ms, got %.1fms", p95)
	}
}

func feedChunkerAll(text string, step int) []string {
	c := chunker.New(chunker.DefaultConfig())
	var out []string
	for i := 0; i < len(text); i += step {
		j := i + step
		if j > len(text) {
			j = len(text)
		}
		out = append(out, c.Feed(text[i:j])...)
	}
	if rem := c.Flush(); rem != "" {
		out = append(out, rem)
	}
	return out
}

// TestCodeSwitchingChunkerBoundariesAndLatency verifies mixed ZH/EN streaming
// chunker boundaries, zero text loss across delta sizes, decimal protection,
// and early first-chunk emission for low TTS TTFB.
func TestCodeSwitchingChunkerBoundariesAndLatency(t *testing.T) {
	t.Run("early_cjk_clause_first_chunk", func(t *testing.T) {
		text := "好的，我帮您查一下 order status，请稍等片刻。订单预计明天送达。"
		// Feed token-by-token (3 bytes ~ 1 CJK rune) and verify the first chunk
		// flushes early at a clause boundary before the full reply finishes.
		c := chunker.New(chunker.DefaultConfig())
		var firstChunk string
		runesFed := 0
		for _, r := range text {
			runesFed++
			chunks := c.Feed(string(r))
			if len(chunks) > 0 && firstChunk == "" {
				firstChunk = chunks[0]
				break
			}
		}
		if firstChunk == "" {
			t.Fatal("expected early first chunk before end of mixed ZH/EN utterance")
		}
		if runesFed > 25 {
			t.Fatalf("first chunk emitted too late (%d runes fed): %q", runesFed, firstChunk)
		}
		if !strings.HasSuffix(firstChunk, "，") && !strings.HasSuffix(firstChunk, "。") {
			t.Fatalf("unexpected first-chunk boundary: %q", firstChunk)
		}
		t.Logf("first chunk emitted at %d runes: %q", runesFed, firstChunk)
	})

	t.Run("mixed_sentences_decimal_safe_and_zero_loss", func(t *testing.T) {
		samples := []string{
			"好的没问题。Your order #3.5 已发货，预计 tomorrow afternoon 送达！需要 tracking number 吗？",
			"Sure, I can check that. 您的账单金额是 19.99 dollars，已经自动扣款。Anything else?",
			"明白，我帮您取消这个 booking 了。稍后会发送 confirmation email 到您的邮箱。",
		}
		for _, text := range samples {
			for _, step := range []int{1, 3, 7, 64} {
				chunks := feedChunkerAll(text, step)
				if len(chunks) < 2 {
					t.Fatalf("step=%d expected multiple chunks for %q, got %q", step, text, chunks)
				}
				// Verify decimal numbers are never split across chunk boundaries.
				for _, ch := range chunks {
					if strings.HasSuffix(ch, "3.") || strings.HasSuffix(ch, "19.") {
						t.Fatalf("step=%d split decimal in chunk %q", step, ch)
					}
				}
				// Verify zero text loss (whitespace-normalized).
				joined := strings.Join(chunks, " ")
				gotCompact := strings.Join(strings.Fields(joined), "")
				wantCompact := strings.Join(strings.Fields(text), "")
				if gotCompact != wantCompact {
					t.Fatalf("step=%d text mismatch:\n got: %q\nwant: %q", step, gotCompact, wantCompact)
				}
			}
		}
	})

	t.Run("punctuation_free_mixed_runon_flushes", func(t *testing.T) {
		text := "好的我马上帮您查一下这个 order status 以及最近的 shipping update 和退款进度请您稍等一下马上就好"
		chunks := feedChunkerAll(text, 4)
		if len(chunks) < 1 {
			t.Fatal("expected at least one chunk")
		}
		// Force-flush safety on long punctuation-free mixed text (> MaxUnflushed).
		longText := strings.Repeat(text+" ", 4)
		longChunks := feedChunkerAll(longText, 5)
		if len(longChunks) < 2 {
			t.Fatalf("expected forced flush on long punctuation-free mixed text (%d runes), got %d chunks",
				utf8.RuneCountInString(longText), len(longChunks))
		}
	})
}

func BenchmarkCodeSwitchingClassifyLocal(b *testing.B) {
	inputs := []string{
		"等一下 check一下 order status",
		"不对 cancel that",
		"hold on 我换个地址",
		"嗯 ok",
		"好的 got it",
		"明白 yeah",
		"我要查一下那个 tracking number",
	}
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		_ = arbiter.ClassifyLocal(inputs[i%len(inputs)], 300)
	}
}
