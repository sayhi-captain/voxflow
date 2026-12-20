package lang

import "testing"

func TestBaseTag(t *testing.T) {
	cases := []struct {
		in   string
		want string
	}{
		{"", ""},
		{"  ", ""},
		{"multi", ""},
		{"MULTI", ""},
		{"en,zh", ""},
		{"en-US", "en"},
		{"zh_CN", "zh"},
		{"pt-BR", "pt"},
		{"es-419", "es"},
		{"JA", "ja"},
	}
	for _, tc := range cases {
		if got := BaseTag(tc.in); got != tc.want {
			t.Errorf("BaseTag(%q) = %q, want %q", tc.in, got, tc.want)
		}
	}
}

func TestCompactScript(t *testing.T) {
	for _, s := range []string{"你好", "こんにちは", "안녕하세요", "สวัสดี", "ສະບາຍດີ", "မင်္ဂလာပါ", "សួស្តី"} {
		if !ContainsCompactScript(s) {
			t.Errorf("ContainsCompactScript(%q) = false, want true", s)
		}
	}
	for _, s := range []string{"hello world", "Hola", "مرحبا", "Привет", "नमस्ते", "12345"} {
		if ContainsCompactScript(s) {
			t.Errorf("ContainsCompactScript(%q) = true, want false", s)
		}
	}
}

func TestResolveTurnLanguage(t *testing.T) {
	cases := []struct {
		name    string
		asrLang string
		text    string
		want    string
	}{
		{"ja_kana", "", "こんにちは、予約を変更したいです", "ja"},
		{"ja_with_kanji_and_en", "zh", "明日の meeting を確認します", "ja"},
		{"ko_hangul", "", "안녕하세요 예약 확인해주세요", "ko"},
		{"zh_han", "en", "自由潜水有点危险", "zh"},
		{"zh_en_han_dominant", "en-US", "我想修改一下我的 order 时间到明天", "zh"},
		{"zh_en_latin_dominant", "en-US", "I want to check the status of this 订单", "en-US"},
		{"zh_en_latin_dominant_bad_tag", "zh", "I want to check the status of this 订单", ""},
		{"ar_default", "", "مرحبا كيف حالك", "ar"},
		{"fa_preserved", "fa-IR", "سلام حال شما چطور است", "fa-IR"},
		{"ur_preserved", "ur", "آپ کیسے ہیں", "ur"},
		{"ru_default", "", "Привет мир", "ru"},
		{"uk_preserved", "uk-UA", "Привіт світ", "uk-UA"},
		{"hi_default", "", "आज मौसम अच्छा है", "hi"},
		{"mr_preserved", "mr", "तुम्ही कसे आहात", "mr"},
		{"th_default", "", "สวัสดีครับ", "th"},
		{"he_default", "", "שלום מה שלומך", "he"},
		{"el_default", "", "Γεια σου κόσμε", "el"},
		{"bn_default", "", "আপনি কেমন আছেন", "bn"},
		{"ta_default", "", "வணக்கம்", "ta"},
		{"te_default", "", "నమస్కారం", "te"},
		{"ka_default", "", "გამარჯობა", "ka"},
		{"hy_default", "", "Բարև", "hy"},
		{"am_default", "", "ሰላም", "am"},
		{"es_preserved", "es-ES", "Hola, quiero cambiar mi reserva", "es-ES"},
		{"fr_preserved", "fr-FR", "Bonjour, je voudrais annuler", "fr-FR"},
		{"de_preserved", "de-DE", "Hallo, ich möchte buchen", "de-DE"},
		{"pt_br_preserved", "pt-BR", "Olá, preciso de ajuda", "pt-BR"},
		{"vi_preserved", "vi-VN", "Xin chào bạn", "vi-VN"},
		{"tr_preserved", "tr-TR", "Merhaba nasıl yardımcı olabilirsiniz", "tr-TR"},
		{"contradiction_zh_on_latin", "zh", "prepare forthediving", ""},
		{"contradiction_ar_on_latin", "ar-SA", "hello world", ""},
		{"multi_cleared_on_digits", "multi", "1234", ""},
		{"empty_text_keeps_asr", "fr-FR", "", "fr-FR"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if got := ResolveTurnLanguage(tc.asrLang, tc.text); got != tc.want {
				t.Errorf("ResolveTurnLanguage(%q, %q) = %q, want %q", tc.asrLang, tc.text, got, tc.want)
			}
		})
	}
}
