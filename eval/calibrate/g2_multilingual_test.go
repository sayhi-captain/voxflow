package calibrate

import (
	"strings"
	"testing"
	"unicode/utf8"

	"github.com/sayhi-captain/voxflow/eval/dataset"
	"github.com/sayhi-captain/voxflow/internal/arbiter"
	"github.com/sayhi-captain/voxflow/internal/chunker"
)

// TestDuplexG2MultilingualGate extends G2 full-duplex barge-in verification
// beyond EN/ZH to Japanese (JA), Korean (KO), Spanish (ES), French (FR),
// German (DE), Arabic (AR), Thai (TH), and cross-lingual code-switching
// (JA/EN, ES/EN, AR/EN), asserting all G2 gate thresholds.
func TestDuplexG2MultilingualGate(t *testing.T) {
	cases := []duplexCase{
		// Substantive interruptions across 8+ languages and code-switching
		{name: "ja_interrupt_change", kind: dataset.SpanInterrupt, overlapMs: 500, asrText: "予約を明日に変更してください", asrDelay: 160},
		{name: "ja_interrupt_question", kind: dataset.SpanInterrupt, overlapMs: 380, asrText: "ちょっと待って？", asrDelay: 130},
		{name: "ko_interrupt_change", kind: dataset.SpanInterrupt, overlapMs: 520, asrText: "예약을 내일로 바꿔주세요", asrDelay: 170},
		{name: "es_interrupt_address", kind: dataset.SpanInterrupt, overlapMs: 520, asrText: "quiero cambiar la dirección de envío", asrDelay: 170},
		{name: "fr_interrupt_cancel", kind: dataset.SpanInterrupt, overlapMs: 520, asrText: "je voudrais annuler ma réservation", asrDelay: 170},
		{name: "de_interrupt_time", kind: dataset.SpanInterrupt, overlapMs: 520, asrText: "bitte ändern Sie den Termin auf Freitag", asrDelay: 170},
		{name: "ar_interrupt_change", kind: dataset.SpanInterrupt, overlapMs: 520, asrText: "أريد تغيير موعد الحجز إلى غدا", asrDelay: 170},
		{name: "th_interrupt_order", kind: dataset.SpanInterrupt, overlapMs: 520, asrText: "ขอเปลี่ยนเวลาจัดส่งเป็นพรุ่งนี้ครับ", asrDelay: 170},
		{name: "cs_ja_en_interrupt", kind: dataset.SpanInterrupt, overlapMs: 520, asrText: "明日の meeting をキャンセルしてください", asrDelay: 170},
		{name: "cs_es_en_interrupt", kind: dataset.SpanInterrupt, overlapMs: 520, asrText: "necesito revisar el tracking number ahora", asrDelay: 170},
		{name: "cs_ar_en_interrupt", kind: dataset.SpanInterrupt, overlapMs: 520, asrText: "ممكن تغيير ال delivery time للغد", asrDelay: 170},

		// Brief backchannels across JA, KO, ES, FR, DE, AR, TH, and code-switching
		{name: "ja_bc_hai", kind: dataset.SpanBackchannel, overlapMs: 250, asrText: "はい", asrDelay: 150},
		{name: "ja_bc_un", kind: dataset.SpanBackchannel, overlapMs: 240, asrText: "うん", asrDelay: 140},
		{name: "ko_bc_ne", kind: dataset.SpanBackchannel, overlapMs: 240, asrText: "네", asrDelay: 140},
		{name: "es_bc_si", kind: dataset.SpanBackchannel, overlapMs: 250, asrText: "sí", asrDelay: 150},
		{name: "fr_bc_oui", kind: dataset.SpanBackchannel, overlapMs: 250, asrText: "oui", asrDelay: 150},
		{name: "de_bc_ja", kind: dataset.SpanBackchannel, overlapMs: 240, asrText: "ja", asrDelay: 150},
		{name: "ar_bc_naam", kind: dataset.SpanBackchannel, overlapMs: 260, asrText: "نعم", asrDelay: 150},
		{name: "th_bc_khrap", kind: dataset.SpanBackchannel, overlapMs: 250, asrText: "ครับ", asrDelay: 150},
		{name: "cs_ja_en_bc", kind: dataset.SpanBackchannel, overlapMs: 260, asrText: "はい ok", asrDelay: 150},
		{name: "cs_es_en_bc", kind: dataset.SpanBackchannel, overlapMs: 260, asrText: "sí ok", asrDelay: 150},

		// Non-speech noise
		{name: "noise_sigh", kind: dataset.SpanNoise, overlapMs: 210, asrText: "", asrDelay: 0},
		{name: "noise_click", kind: dataset.SpanNoise, overlapMs: 200, asrText: "", asrDelay: 0},
	}

	vadOnly := runDuplexSuite(t, arbiter.BargeVADOnly, cases)
	twoStage := runDuplexSuite(t, arbiter.BargeTwoStage, cases)
	rep := CompareG2(vadOnly, twoStage, DefaultG2Thresholds())

	t.Logf("Multilingual VAD-only:  recall=%.2f fbr=%.2f p50=%.1fms p95=%.1fms",
		deref(vadOnly.InterruptionRecall), deref(vadOnly.FBR), deref(vadOnly.TimeToStopP50), deref(vadOnly.TimeToStopP95))
	t.Logf("Multilingual Two-stage: recall=%.2f fbr=%.2f rel_red=%.2f p50=%.1fms p95=%.1fms resume=%.2f pass=%v failures=%v",
		deref(twoStage.InterruptionRecall), deref(twoStage.FBR), deref(rep.FBRRelativeReduction),
		deref(twoStage.TimeToStopP50), deref(twoStage.TimeToStopP95),
		deref(twoStage.FalseInterruptResumeRate), rep.Pass, rep.Failures)

	if !rep.Pass {
		t.Fatalf("Multilingual G2 gate failed: %v", rep.Failures)
	}
}

// TestChunkerMultilingualLatencyAndLosslessness checks zero-loss streaming
// chunking and early first-chunk emission across non-Latin, RTL, Indic,
// compact-script, and Latin languages.
func TestChunkerMultilingualLatencyAndLosslessness(t *testing.T) {
	samples := []struct {
		name      string
		text      string
		maxRunes  int
		minChunks int
	}{
		{"ja", "承知しました、明日の会議を確認します。少々お待ちください。予定は十時からです。", 25, 2},
		{"ko", "네 알겠습니다. 내일 예약 시간을 확인해 드리겠습니다! 잠시만 기다려 주세요.", 30, 2},
		{"ar", "بالتأكيد، سأتحقق من حالة طلبك الآن. هل تحتاج إلى مساعدة أخرى؟", 30, 2},
		{"hi", "जी बिल्कुल। मैं अभी आपका ऑर्डर स्टेटस देख रहा हूँ। कृपया थोड़ी देर प्रतीक्षा करें।", 30, 2},
		{"th", "ได้เลยครับ เดี๋ยวผมตรวจสอบสถานะคำสั่งซื้อให้สักครู่ครับ " + strings.Repeat("กรุณารอสักครู่ครับ", 10), 170, 2},
		{"es", "Claro, puedo revisar tu reserva ahora mismo. El vuelo sale mañana a las 10.5 horas. ¿Necesitas algo más?", 50, 2},
		{"fr", "D'accord, je vérifie votre commande immédiatement. La livraison est prévue pour demain matin. Autre chose?", 55, 2},
		{"de", "Gerne, ich prüfe Ihren Termin sofort. Die Lieferung kommt morgen um 14.5 Uhr an. Kann ich noch helfen?", 50, 2},
		{"cs_ja_en", "かしこまりました、order status を確認しています。準備ができ次第ご連絡します。", 30, 2},
	}

	for _, sc := range samples {
		t.Run(sc.name, func(t *testing.T) {
			// Early first-chunk emission when streamed rune by rune.
			c := chunker.New(chunker.DefaultConfig())
			var first string
			fed := 0
			for _, r := range sc.text {
				fed++
				if out := c.Feed(string(r)); len(out) > 0 {
					first = out[0]
					break
				}
			}
			if first == "" {
				t.Fatalf("%s: expected early first chunk before stream end", sc.name)
			}
			if fed > sc.maxRunes {
				t.Fatalf("%s: first chunk emitted too late (%d runes > %d): %q", sc.name, fed, sc.maxRunes, first)
			}

			// Zero-loss invariant across varying UTF-8 slice boundaries.
			for _, step := range []int{1, 3, 7, 64} {
				chunks := feedChunkerAll(sc.text, step)
				if len(chunks) < sc.minChunks {
					t.Fatalf("%s step=%d: got %d chunks (%q), want >= %d", sc.name, step, len(chunks), chunks, sc.minChunks)
				}
				got := strings.Join(strings.Fields(strings.Join(chunks, " ")), "")
				want := strings.Join(strings.Fields(sc.text), "")
				if got != want {
					t.Fatalf("%s step=%d: text mismatch\n got: %q\nwant: %q", sc.name, step, got, want)
				}
				if utf8.RuneCountInString(got) != utf8.RuneCountInString(want) {
					t.Fatalf("%s step=%d: rune count mismatch", sc.name, step)
				}
			}
		})
	}
}
