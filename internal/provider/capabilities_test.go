package provider

import "testing"

func TestModelCapSupportsLanguageAndSelection(t *testing.T) {
	models := []ModelCap{
		{
			Model:       "aura-asteria-en",
			Family:      "aura-1",
			Endpoint:    "wss://api.deepgram.com/v1/speak",
			Languages:   []string{"en"},
			LangModels:  map[string]string{"en": "aura-asteria-en"},
			CostPerUnit: 0.015,
			Priority:    0,
		},
		{
			Model:       "aura-2-thalia-en",
			Family:      "aura-2",
			Endpoint:    "wss://api.deepgram.com/v1/speak",
			Languages:   []string{"en", "es", "ja"},
			LangModels:  map[string]string{"en": "aura-2-thalia-en", "es": "aura-2-selena-es", "ja": "aura-2-fujin-ja"},
			CostPerUnit: 0.030,
			Priority:    1,
		},
		{
			Model:       "flux-sienna-en",
			Family:      "flux",
			Endpoint:    "wss://api.deepgram.com/v2/speak",
			Languages:   []string{"en", "zh", "es", "ja"},
			LangModels:  map[string]string{"en": "flux-sienna-en", "zh": "flux-bo-zh", "es": "flux-carmen-es", "ja": "flux-ayumi-ja"},
			CostPerUnit: 0.045,
			Priority:    2,
		},
	}

	// English picks cheapest capable model (aura-1).
	mc, modelID, ok := SelectModel(models, "en-US", "")
	if !ok || mc.Family != "aura-1" || modelID != "aura-asteria-en" {
		t.Fatalf("en-US: got (%v, %q, %v), want aura-1/aura-asteria-en", mc.Family, modelID, ok)
	}

	// Spanish picks aura-2 (cheaper than flux).
	mc, modelID, ok = SelectModel(models, "es", "")
	if !ok || mc.Family != "aura-2" || modelID != "aura-2-selena-es" {
		t.Fatalf("es: got (%v, %q, %v), want aura-2/aura-2-selena-es", mc.Family, modelID, ok)
	}

	// Chinese falls back automatically to flux even when preferredModel is aura-1.
	mc, modelID, ok = SelectModel(models, "zh-CN", "aura-asteria-en")
	if !ok || mc.Family != "flux" || modelID != "flux-bo-zh" || mc.Endpoint != "wss://api.deepgram.com/v2/speak" {
		t.Fatalf("zh-CN with aura-1 pref: got (%v, %q, %q, %v)", mc.Family, modelID, mc.Endpoint, ok)
	}

	// Explicit capable preference is preserved.
	mc, modelID, ok = SelectModel(models, "en", "flux-sienna-en")
	if !ok || mc.Family != "flux" || modelID != "flux-sienna-en" {
		t.Fatalf("en with flux pref: got (%v, %q, %v)", mc.Family, modelID, ok)
	}

	// Multi-language requirement needing both en and zh picks flux.
	mc, modelID, ok = SelectModel(models, "zh,en", "")
	if !ok || mc.Family != "flux" || modelID != "flux-bo-zh" {
		t.Fatalf("zh,en: got (%v, %q, %v), want flux/flux-bo-zh", mc.Family, modelID, ok)
	}

	// Unsupported language returns ok=false.
	if _, _, ok := SelectModel(models, "ar", ""); ok {
		t.Fatal("expected ar to return ok=false")
	}
	if ModelsSupportLanguage(models, "ar") {
		t.Fatal("expected ModelsSupportLanguage(ar)=false")
	}
	if !ModelsSupportLanguage(models, "zh") {
		t.Fatal("expected ModelsSupportLanguage(zh)=true")
	}
}
