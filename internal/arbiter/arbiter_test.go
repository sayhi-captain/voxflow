package arbiter

import "testing"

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

func TestDynamicEndpointingAdjustsWindowByUtterance(t *testing.T) {
	const (
		base       = 12000 // 750 ms @ 16 kHz
		hesitation = 19200 // 1200 ms
		terminal   = 7200  // 450 ms
	)

	t.Run("hesitation_relaxes_to_1200ms", func(t *testing.T) {
		d := NewDynamic(base, hesitation, terminal)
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
		d := NewDynamic(base, hesitation, terminal)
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
		d := NewDynamic(base, hesitation, terminal)
		d.OnSpeechStart(0)
		d.OnText("Okay. Bye bye.")
		d.OnSpeechEnd(16000)
		if dec := d.Tick(16000 + terminal); !dec.Commit {
			t.Fatal("did not commit at 450ms for multi-clause farewell")
		}
	})

	t.Run("normal_utterance_uses_baseline_750ms", func(t *testing.T) {
		d := NewDynamic(base, hesitation, terminal)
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

func TestNewEndpointStrategies(t *testing.T) {
	if _, err := NewEndpoint(EndpointConfig{Strategy: StrategyFixed, BaseSamples: 8000}); err != nil {
		t.Fatalf("fixed strategy failed: %v", err)
	}
	if _, err := NewEndpoint(EndpointConfig{Strategy: StrategyDynamicLexical, BaseSamples: 12000}); err != nil {
		t.Fatalf("dynamic_lexical strategy failed: %v", err)
	}
	if _, err := NewEndpoint(EndpointConfig{Strategy: StrategySmartTurn, BaseSamples: 12000}); err == nil {
		t.Fatal("smart_turn placeholder should return ErrModelNotImplemented")
	}
	if _, err := NewEndpoint(EndpointConfig{Strategy: "unknown", BaseSamples: 12000}); err == nil {
		t.Fatal("unknown strategy should error")
	}
}
