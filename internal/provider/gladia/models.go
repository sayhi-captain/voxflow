package gladia

import "github.com/sayhi-captain/voxflow/internal/provider"

// ASRModels declares Gladia Live V2 streaming ASR model capabilities and
// self-serve real-time rates (EUR/min, https://www.gladia.io/pricing and
// https://eu.docs.gladia.io/pre-recorded/supported-languages/, Dec 2026).
//
// Solaria-3 (€0.35/hr = €0.0058/min) is cheaper and higher-accuracy than
// Solaria-1 (€0.43/hr = €0.0072/min), supporting 42+ languages (including zh,
// yue, en, ja, ko) with real-time code-switching. Solaria-1 covers 100
// languages for rare languages outside Solaria-3's set.
var ASRModels = []provider.ModelCap{
	{
		Model:    "solaria-3",
		Family:   "solaria-3",
		Endpoint: DefaultURL,
		Languages: []string{
			"ar", "as", "bn", "yue", "zh", "cs", "da", "nl", "en", "tl",
			"fi", "fr", "de", "el", "gu", "he", "hi", "hu", "id", "it",
			"ja", "kn", "ko", "mk", "ms", "ml", "mr", "ne", "no", "fa",
			"pl", "pt", "pa", "ro", "ru", "es", "sv", "ta", "te", "th",
			"tr", "ur", "vi",
		},
		CostPerUnit: 0.0058, // €0.35/hr real-time (cheapest & recommended)
		Priority:    0,
	},
	{
		Model:       "solaria-1",
		Family:      "solaria-1",
		Endpoint:    DefaultURL,
		Languages:   []string{"*"},
		CostPerUnit: 0.0072, // €0.43/hr real-time (100 languages fallback)
		Priority:    1,
	},
}
