package deepgram

import (
	"strings"

	"github.com/sayhi-captain/voxflow/internal/provider"
)

const (
	// DefaultTTSURL is Deepgram's v1 streaming WebSocket TTS endpoint (Aura-1 / Aura-2).
	DefaultTTSURL = "wss://api.deepgram.com/v1/speak"
	// DefaultFluxTTSURL is Deepgram's v2 streaming WebSocket TTS endpoint (Flux TTS).
	DefaultFluxTTSURL = "wss://api.deepgram.com/v2/speak"
	// DefaultTTSModel selects Deepgram Aura-1, the lowest-cost English TTS model ($0.015/1k chars).
	DefaultTTSModel = "aura-asteria-en"
	// DefaultFluxZHModel selects Deepgram Flux TTS Mandarin voice for Chinese ($0.045/1k chars).
	DefaultFluxZHModel = "flux-bo-zh"
	// DefaultASRModel selects Deepgram Nova-3, the lowest-cost streaming ASR model ($0.0048/min mono).
	DefaultASRModel = "nova-3"
)

// DefaultFluxASRURL is Deepgram's v2 streaming STT endpoint used by Flux STT.
var DefaultFluxASRURL = strings.Replace(DefaultURL, "/v1/listen", "/v2/listen", 1)

// ASRModels declares Deepgram streaming STT model capabilities and pay-as-you-go
// rates (USD/min). Update this table as Deepgram expands model language support
// or changes pricing; callers select via provider.SelectModel without touching
// pipeline code.
var ASRModels = []provider.ModelCap{
	{
		Model:       "nova-3",
		Family:      "nova-3",
		Endpoint:    DefaultURL,
		Languages:   []string{"*"},
		CostPerUnit: 0.0048, // mono $0.0048/min, multi $0.0058/min (cheapest streaming STT)
		Priority:    0,
	},
	{
		Model:       "nova-2",
		Family:      "nova-2",
		Endpoint:    DefaultURL,
		Languages:   []string{"*"},
		CostPerUnit: 0.00583, // $0.35/hr legacy
		Priority:    1,
	},
	{
		Model:       "flux",
		Family:      "flux",
		Endpoint:    DefaultFluxASRURL,
		Languages:   []string{"*"},
		CostPerUnit: 0.0065, // EN $0.0065/min, multi $0.0078/min (requires /v2/listen)
		Priority:    2,
	},
}

// TTSModels declares Deepgram TTS model capabilities and pay-as-you-go rates
// (USD per 1k characters, https://deepgram.com/pricing and
// https://developers.deepgram.com/docs/tts-models-languages-overview).
// Selection always chooses the lowest-cost model supporting the requested language.
var TTSModels = []provider.ModelCap{
	{
		Model:        "aura-asteria-en",
		Family:       "aura-1",
		Endpoint:     DefaultTTSURL,
		DefaultVoice: "aura-asteria-en",
		Languages:    []string{"en"},
		LangModels: map[string]string{
			"en": "aura-asteria-en",
		},
		CostPerUnit: 0.015, // cheapest TTS ($0.015 / 1k chars)
		Priority:    0,
	},
	{
		Model:        "aura-2-thalia-en",
		Family:       "aura-2",
		Endpoint:     DefaultTTSURL,
		DefaultVoice: "aura-2-thalia-en",
		Languages:    []string{"en", "es", "de", "fr", "nl", "it", "ja"},
		LangModels: map[string]string{
			"en": "aura-2-thalia-en",
			"es": "aura-2-selena-es",
			"de": "aura-2-viktoria-de",
			"fr": "aura-2-agathe-fr",
			"nl": "aura-2-beatrix-nl",
			"it": "aura-2-melia-it",
			"ja": "aura-2-fujin-ja",
		},
		CostPerUnit: 0.030, // $0.030 / 1k chars
		Priority:    1,
	},
	{
		Model:        "flux-sienna-en",
		Family:       "flux",
		Endpoint:     DefaultFluxTTSURL,
		DefaultVoice: "flux-sienna-en",
		Languages: []string{
			"en", "bn", "bg", "ca", "zh", "hr", "cs", "da", "nl", "et",
			"fi", "fr", "de", "el", "gu", "hi", "hu", "id", "it", "ja",
			"kn", "ko", "lv", "lt", "ms", "mr", "no", "pl", "pt", "ro",
			"ru", "sk", "sl", "es", "sv", "tl", "ta", "te", "tr", "uk",
			"ur", "vi",
		},
		LangModels: map[string]string{
			"en": "flux-sienna-en",
			"zh": DefaultFluxZHModel,
			"ja": "flux-ayumi-ja",
			"ko": "flux-eunji-ko",
			"fr": "flux-camille-fr",
			"de": "flux-sonja-de",
			"es": "flux-carmen-es",
			"pt": "flux-bianca-pt",
			"ru": "flux-natalia-ru",
			"it": "flux-chiara-it",
			"nl": "flux-anouk-nl",
			"hi": "flux-anjali-hi",
			"vi": "flux-hoa-vi",
			"id": "flux-dewi-id",
			"tr": "flux-zeynep-tr",
			"pl": "flux-ewa-pl",
			"sv": "flux-frida-sv",
			"da": "flux-pernille-da",
			"no": "flux-ida-no",
			"fi": "flux-kirsi-fi",
			"th": "flux-sienna-en",
		},
		CostPerUnit: 0.045, // $0.045 / 1k chars (supports zh & 41 other languages on /v2/speak)
		Priority:    2,
	},
}
