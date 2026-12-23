package arbiter

import (
	"math"
	"testing"
)

func TestFixedCommitsAtWindowOnce(t *testing.T) {
	f := NewFixed(8000) // 500 ms
	f.OnSpeechStart(0)
	f.OnSpeechEnd(16000)
	if d := f.Tick(16000 + 7999); d.Commit {
		t.Fatal("committed early")
	}
	d := f.Tick(16000 + 8000)
	if !d.Commit || d.SpeechEndTs != 16000 || d.SilenceSamples != 8000 {
		t.Fatalf("decision = %+v", d)
	}
	if f.Tick(16000 + 9000).Commit {
		t.Fatal("committed twice for one speech end")
	}
}

func TestFixedSpeechResumeCancelsPending(t *testing.T) {
	f := NewFixed(8000)
	f.OnSpeechEnd(1000)
	f.OnSpeechStart(5000) // resumed inside the window
	if f.Tick(20000).Commit {
		t.Fatal("committed while user is speaking")
	}
	f.OnSpeechEnd(10000)
	if d := f.Tick(18000); !d.Commit || d.SpeechEndTs != 10000 {
		t.Fatalf("decision = %+v", d)
	}
}

func TestFixedIdleNeverCommits(t *testing.T) {
	f := NewFixed(100)
	if f.Tick(1 << 40).Commit {
		t.Fatal("committed with no speech")
	}
}

func testLexicalConfig() LexicalConfig {
	return LexicalConfig{
		HesitationWords: []string{"yeah", "um", "嗯", "那个", "就是"},
		TerminalPhrases: []string{"bye bye", "goodbye", "再见", "拜拜"},
	}
}

func TestDynamicEndpointingAdjustsWindowByUtterance(t *testing.T) {
	const (
		base       = 12000 // 750 ms @ 16 kHz
		hesitation = 19200 // 1200 ms
		terminal   = 7200  // 450 ms
	)
	clf := NewLexicalClassifier(testLexicalConfig())

	t.Run("hesitation_relaxes_to_1200ms", func(t *testing.T) {
		d := NewDynamicWithClassifier(base, hesitation, terminal, clf)
		d.OnSpeechStart(0)
		d.OnText("yeah, um")
		d.OnSpeechEnd(16000)
		if dec := d.Tick(16000 + base); dec.Commit {
			t.Fatal("committed at 750ms for short hesitation")
		}
		if dec := d.Tick(16000 + hesitation); !dec.Commit {
			t.Fatal("did not commit at 1200ms for short hesitation")
		}
	})

	t.Run("terminal_tightens_to_450ms", func(t *testing.T) {
		d := NewDynamicWithClassifier(base, hesitation, terminal, clf)
		d.OnSpeechStart(0)
		d.OnText("Bye bye!")
		d.OnSpeechEnd(16000)
		if dec := d.Tick(16000 + terminal - 1); dec.Commit {
			t.Fatal("committed before 450ms")
		}
		if dec := d.Tick(16000 + terminal); !dec.Commit {
			t.Fatal("did not commit at 450ms for terminal phrase")
		}
	})

	t.Run("terminal_suffix_matches_multi_clause_farewell", func(t *testing.T) {
		d := NewDynamicWithClassifier(base, hesitation, terminal, clf)
		d.OnSpeechStart(0)
		d.OnText("Okay. Bye bye.")
		d.OnSpeechEnd(16000)
		if dec := d.Tick(16000 + terminal); !dec.Commit {
			t.Fatal("did not commit at 450ms for multi-clause farewell")
		}
	})

	t.Run("normal_utterance_uses_baseline_750ms", func(t *testing.T) {
		d := NewDynamicWithClassifier(base, hesitation, terminal, clf)
		d.OnSpeechStart(0)
		d.OnText("What is the weather in Tokyo")
		d.OnSpeechEnd(16000)
		if dec := d.Tick(16000 + terminal); dec.Commit {
			t.Fatal("committed early for normal sentence")
		}
		if dec := d.Tick(16000 + base); !dec.Commit {
			t.Fatal("did not commit at baseline 750ms")
		}
	})
}

func TestLexicalClassifierChineseTokenization(t *testing.T) {
	clf := NewLexicalClassifier(testLexicalConfig())

	cases := []struct {
		text string
		want TurnKind
	}{
		{"嗯", TurnHesitation},
		{"嗯那个", TurnHesitation},
		{"嗯嗯", TurnHesitation},
		{"那个就是", TurnHesitation},
		{"嗯，那个", TurnHesitation},
		{"um那个", TurnHesitation},
		{"嗯那个就是", TurnNeutral}, // 3 tokens exceeds default maxWords=2
		{"那个苹果多少钱", TurnNeutral},
		{"andor", TurnNeutral}, // non-CJK must not split without space
		{"再见", TurnTerminal},
		{"好的再见", TurnTerminal},
		{"行吧拜拜", TurnTerminal},
		{"notgoodbye", TurnNeutral}, // English suffix requires word boundary
	}
	for _, tc := range cases {
		got, _ := clf.Classify(tc.text)
		if got != tc.want {
			t.Errorf("Classify(%q) = %v, want %v", tc.text, got, tc.want)
		}
	}
}

func TestDynamicProbComputesWindowOnArrival(t *testing.T) {
	const (
		fallback = 8000  // 500 ms
		wMin     = 3200  // 200 ms
		wMax     = 24000 // 1500 ms
	)
	cfg := DynamicProbConfig{
		FallbackSamples: fallback,
		WMinSamples:     wMin,
		WMaxSamples:     wMax,
		PHi:             0.8,
		PLo:             0.3,
	}

	t.Run("fallback_without_prediction", func(t *testing.T) {
		d := NewDynamicProb(cfg)
		d.OnSpeechStart(0)
		d.OnSpeechEnd(16000)
		if d.Window() != fallback {
			t.Fatalf("initial window = %d, want %d", d.Window(), fallback)
		}
		if d.Tick(16000 + fallback - 1).Commit {
			t.Fatal("committed before fallback window")
		}
		if !d.Tick(16000 + fallback).Commit {
			t.Fatal("did not commit at fallback window")
		}
	})

	t.Run("low_prob_relaxes_to_wmax", func(t *testing.T) {
		d := NewDynamicProb(cfg)
		d.OnSpeechStart(0)
		d.OnSpeechEnd(16000)
		d.OnEOUProb(0.1, 1, 16000+2048)
		if d.Window() != wMax {
			t.Fatalf("window = %d, want %d", d.Window(), wMax)
		}
		if d.Tick(16000 + fallback).Commit {
			t.Fatal("committed at fallback despite low EOU prob")
		}
		if !d.Tick(16000 + wMax).Commit {
			t.Fatal("did not commit at wMax")
		}
	})

	t.Run("high_prob_tightens_to_wmin", func(t *testing.T) {
		d := NewDynamicProb(cfg)
		d.OnSpeechStart(0)
		d.OnSpeechEnd(16000)
		d.OnEOUProb(0.9, 1, 16000+2048)
		if d.Window() != wMin {
			t.Fatalf("window = %d, want %d", d.Window(), wMin)
		}
		if d.Tick(16000 + wMin - 1).Commit {
			t.Fatal("committed before wMin")
		}
		if !d.Tick(16000 + wMin).Commit {
			t.Fatal("did not commit at wMin")
		}
	})

	t.Run("midpoint_interpolates_and_ignores_stale_or_nan", func(t *testing.T) {
		d := NewDynamicProb(cfg)
		d.OnSpeechStart(0)
		d.OnSpeechEnd(16000)
		d.OnEOUProb(0.55, 2, 18000) // exact midpoint between 0.3 and 0.8
		wantMid := int64((wMin + wMax) / 2)
		if d.Window() != wantMid {
			t.Fatalf("midpoint window = %d, want %d", d.Window(), wantMid)
		}
		// Stale turn, earlier timestamp, and NaN must be ignored.
		d.OnEOUProb(0.99, 1, 20000)
		d.OnEOUProb(0.99, 2, 17000)
		d.OnEOUProb(math.NaN(), 2, 19000)
		if d.Window() != wantMid {
			t.Fatalf("stale/NaN update mutated window to %d, want %d", d.Window(), wantMid)
		}
	})
}

func TestNewEndpointStrategies(t *testing.T) {
	if _, err := NewEndpoint(EndpointConfig{Strategy: StrategyFixed, BaseSamples: 8000}); err != nil {
		t.Fatalf("fixed strategy failed: %v", err)
	}
	if _, err := NewEndpoint(EndpointConfig{Strategy: StrategyDynamicLexical, BaseSamples: 12000}); err != nil {
		t.Fatalf("dynamic_lexical strategy failed: %v", err)
	}
	ep, err := NewEndpoint(EndpointConfig{Strategy: StrategyDynamicProb, BaseSamples: 8000, WMinSamples: 3200, WMaxSamples: 24000, PHi: 0.8, PLo: 0.3})
	if err != nil {
		t.Fatalf("dynamic_prob strategy failed: %v", err)
	}
	if _, ok := ep.(ProbAware); !ok {
		t.Fatal("dynamic_prob endpoint does not implement ProbAware")
	}
	if _, err := NewEndpoint(EndpointConfig{Strategy: "smart_turn", BaseSamples: 12000}); err == nil {
		t.Fatal("deprecated smart_turn strategy name should be rejected")
	}
	if _, err := NewEndpoint(EndpointConfig{Strategy: "unknown", BaseSamples: 12000}); err == nil {
		t.Fatal("unknown strategy should error")
	}
}

func TestDynamicProbDigitDictationExtendsToWMaxDigit(t *testing.T) {
	const (
		fallback  = 8000  // 500 ms
		wMin      = 3200  // 200 ms
		wMax      = 24000 // 1500 ms
		wMaxDigit = 40000 // 2500 ms
	)
	d := NewDynamicProb(DynamicProbConfig{
		FallbackSamples:  fallback,
		WMinSamples:      wMin,
		WMaxSamples:      wMax,
		WMaxDigitSamples: wMaxDigit,
		PHi:              0.8,
		PLo:              0.3,
	})
	d.OnSpeechStart(0)
	d.OnText("我的手机号是138")
	d.OnSpeechEnd(16000)
	d.OnEOUProb(0.2, 1, 18000)
	if d.Window() != wMaxDigit {
		t.Fatalf("digit dictation window = %d, want %d", d.Window(), wMaxDigit)
	}
	if d.Tick(16000 + wMax).Commit {
		t.Fatal("committed at standard wMax during digit dictation")
	}
	if !d.Tick(16000 + wMaxDigit).Commit {
		t.Fatal("did not commit at wMaxDigit")
	}
}

type stubClassifier struct {
	kind TurnKind
}

func (s stubClassifier) Classify(string) (TurnKind, float64) { return s.kind, 0.99 }

func TestDynamicProbTerminalFastPath(t *testing.T) {
	const (
		fallback = 12000 // 750 ms
		wMin     = 4800  // 300 ms
		wMax     = 24000 // 1500 ms
		terminal = 7200  // 450 ms
	)

	t.Run("caps_low_prob_farewell_at_terminal_window", func(t *testing.T) {
		d := NewDynamicProb(DynamicProbConfig{
			FallbackSamples: fallback,
			WMinSamples:     wMin,
			WMaxSamples:     wMax,
			TerminalSamples: terminal,
			PHi:             0.92,
			PLo:             0.60,
			Classifier:      NewLexicalClassifier(testLexicalConfig()),
		})
		d.OnSpeechStart(0)
		d.OnText("Yeah. Bye bye.")
		d.OnSpeechEnd(16000)
		d.OnEOUProb(0.3386, 1, 18000)
		if d.Window() != terminal {
			t.Fatalf("terminal window = %d, want %d", d.Window(), terminal)
		}
		if d.Tick(16000 + terminal - 1).Commit {
			t.Fatal("committed before terminal window")
		}
		if !d.Tick(16000 + terminal).Commit {
			t.Fatal("did not commit at terminal window")
		}
	})

	t.Run("preserves_faster_wmin_when_prob_high", func(t *testing.T) {
		d := NewDynamicProb(DynamicProbConfig{
			FallbackSamples: fallback,
			WMinSamples:     wMin,
			WMaxSamples:     wMax,
			TerminalSamples: terminal,
			PHi:             0.92,
			PLo:             0.60,
			Classifier:      stubClassifier{kind: TurnTerminal},
		})
		d.OnSpeechStart(0)
		d.OnText("Goodbye")
		d.OnSpeechEnd(16000)
		d.OnEOUProb(0.95, 1, 18000)
		if d.Window() != wMin {
			t.Fatalf("high-prob terminal window = %d, want %d", d.Window(), wMin)
		}
	})

	t.Run("weak_question_mark_does_not_override_low_model_prob", func(t *testing.T) {
		d := NewDynamicProb(DynamicProbConfig{
			FallbackSamples: fallback,
			WMinSamples:     wMin,
			WMaxSamples:     wMax,
			TerminalSamples: terminal,
			PHi:             0.92,
			PLo:             0.60,
			Classifier:      NewLexicalClassifier(LexicalConfig{}),
		})
		d.OnSpeechStart(0)
		d.OnSpeechEnd(16000)
		d.OnEOUProb(0.3747, 1, 18000)
		d.OnText("Hello?")
		if d.Window() != wMax {
			t.Fatalf("low-prob question mark window = %d, want %d (must not cap to terminal %d)", d.Window(), wMax, terminal)
		}
	})

	t.Run("weak_question_mark_caps_when_prob_at_or_above_plo", func(t *testing.T) {
		d := NewDynamicProb(DynamicProbConfig{
			FallbackSamples: fallback,
			WMinSamples:     wMin,
			WMaxSamples:     wMax,
			TerminalSamples: terminal,
			PHi:             0.92,
			PLo:             0.60,
			Classifier:      NewLexicalClassifier(LexicalConfig{}),
		})
		d.OnSpeechStart(0)
		d.OnText("Ready?")
		d.OnSpeechEnd(16000)
		d.OnEOUProb(0.65, 1, 18000)
		if d.Window() != terminal {
			t.Fatalf("mid-prob question mark window = %d, want %d", d.Window(), terminal)
		}
	})

	t.Run("weak_question_mark_caps_in_fallback_without_model", func(t *testing.T) {
		d := NewDynamicProb(DynamicProbConfig{
			FallbackSamples: fallback,
			WMinSamples:     wMin,
			WMaxSamples:     wMax,
			TerminalSamples: terminal,
			PHi:             0.92,
			PLo:             0.60,
			Classifier:      NewLexicalClassifier(LexicalConfig{}),
		})
		d.OnSpeechStart(0)
		d.OnText("Hello?")
		d.OnSpeechEnd(16000)
		if d.Window() != terminal {
			t.Fatalf("fallback question mark window = %d, want %d", d.Window(), terminal)
		}
	})
}

func TestSignalObserverSnapshots(t *testing.T) {
	t.Run("dynamic_lexical", func(t *testing.T) {
		d := NewDynamicWithClassifier(12000, 19200, 7200, NewLexicalClassifier(testLexicalConfig()))
		d.OnText("嗯那个")
		sig := d.Signals()
		if sig.TurnKind != "hesitation" || sig.WindowSamples != 19200 {
			t.Fatalf("hesitation signals = %+v", sig)
		}
		d.OnText("好的再见")
		sig = d.Signals()
		if sig.TurnKind != "terminal" || sig.WindowSamples != 7200 {
			t.Fatalf("terminal signals = %+v", sig)
		}
	})

	t.Run("dynamic_prob", func(t *testing.T) {
		d := NewDynamicProb(DynamicProbConfig{
			FallbackSamples:  12000,
			WMinSamples:      4800,
			WMaxSamples:      24000,
			WMaxDigitSamples: 40000,
			TerminalSamples:  7200,
			PHi:              0.92,
			PLo:              0.60,
			Classifier:       NewLexicalClassifier(LexicalConfig{}),
		})
		d.OnSpeechStart(0)
		d.OnText("我的验证码是 1234")
		d.OnSpeechEnd(16000)
		d.OnEOUProb(0.2, 1, 18000)
		sig := d.Signals()
		if !sig.DigitMode || sig.WindowSamples != 40000 {
			t.Fatalf("digit signals = %+v", sig)
		}
	})
}
