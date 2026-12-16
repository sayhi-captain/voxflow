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
