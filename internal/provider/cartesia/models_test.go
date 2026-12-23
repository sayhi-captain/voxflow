package cartesia

import "testing"

func TestResolveModelLanguageSelection(t *testing.T) {
	tts, err := New(Config{APIKey: "test-key", VoiceID: "test-voice"})
	if err != nil {
		t.Fatalf("New error: %v", err)
	}
	if got := tts.ResolveModel("zh-CN"); got != "sonic-3.6" {
		t.Fatalf("ResolveModel(zh-CN) = %q, want sonic-3.6", got)
	}
	if got := tts.ResolveModel("en-US"); got != "sonic-3.6" {
		t.Fatalf("ResolveModel(en-US) = %q, want sonic-3.6", got)
	}
	if got := tts.ResolveModel("ur"); got != "sonic-3.6" {
		t.Fatalf("ResolveModel(ur) = %q, want sonic-3.6", got)
	}

	// Explicit legacy sonic-3 stays on sonic-3 for covered languages, but
	// automatically upgrades to sonic-3.6 for Urdu (ur).
	legacy, err := New(Config{APIKey: "test-key", VoiceID: "test-voice", Model: "sonic-3"})
	if err != nil {
		t.Fatalf("New legacy error: %v", err)
	}
	if got := legacy.ResolveModel("en-US"); got != "sonic-3" {
		t.Fatalf("legacy ResolveModel(en-US) = %q, want sonic-3", got)
	}
	if got := legacy.ResolveModel("ur"); got != "sonic-3.6" {
		t.Fatalf("legacy ResolveModel(ur) = %q, want sonic-3.6", got)
	}
}
