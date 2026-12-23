package cartesia

import "github.com/sayhi-captain/voxflow/internal/provider"

// DefaultModel is the latest GA Cartesia Sonic TTS model id (same ~1 credit/char
// billing rate as older Sonic 3.x models, with 44 supported languages).
const DefaultModel = "sonic-3.6"

var sonic35Languages = []string{
	"en", "de", "es", "fr", "ja", "pt", "zh", "hi", "ko", "it",
	"nl", "pl", "ru", "sv", "tr", "tl", "bg", "ro", "ar", "cs",
	"el", "fi", "hr", "ms", "sk", "da", "ta", "uk", "hu", "no",
	"vi", "bn", "th", "he", "ka", "id", "te", "gu", "kn", "ml",
	"mr", "pa",
}

var sonic36Languages = append(append([]string(nil), sonic35Languages...), "or", "ur")

// TTSModels declares Cartesia Sonic TTS model capabilities and indicative
// Startup-tier overage rates (USD per 1k chars; ~1 credit/char, $45/1M credits
// on Startup).
var TTSModels = []provider.ModelCap{
	{
		Model:       "sonic-3.6",
		Family:      "sonic-3.6",
		Endpoint:    DefaultURL,
		Languages:   sonic36Languages,
		CostPerUnit: 0.045,
		Priority:    0,
	},
	{
		Model:       "sonic-3.5",
		Family:      "sonic-3.5",
		Endpoint:    DefaultURL,
		Languages:   sonic35Languages,
		CostPerUnit: 0.045,
		Priority:    1,
	},
	{
		Model:       "sonic-3",
		Family:      "sonic-3",
		Endpoint:    DefaultURL,
		Languages:   sonic35Languages,
		CostPerUnit: 0.045,
		Priority:    2,
	},
	{
		Model:       "sonic-2",
		Family:      "sonic-2",
		Endpoint:    DefaultURL,
		Languages:   []string{"en", "fr", "de", "es", "pt", "zh", "ja", "hi", "it", "ko", "nl", "pl", "ru", "sv", "tr"},
		CostPerUnit: 0.045,
		Priority:    3,
	},
}
