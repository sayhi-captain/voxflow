package ttsreg

import (
	"context"
	"errors"
	"sync"
	"testing"
	"time"

	"github.com/sayhi-captain/voxflow/internal/provider"
)

type stubSynth struct {
	mu        sync.Mutex
	warmErr   error
	openErr   error
	pushErr   error
	streamErr error
	warmCalls int
	openCalls int
	pushed    []string
	pcmOut    []int16
	closed    bool
}

func (s *stubSynth) Warm(context.Context) error {
	s.mu.Lock()
	s.warmCalls++
	err := s.warmErr
	s.mu.Unlock()
	return err
}

func (s *stubSynth) Open(_ context.Context, _ provider.TTSRequest, sink func(provider.TTSAudio)) (provider.TTSInput, error) {
	s.mu.Lock()
	s.openCalls++
	err := s.openErr
	s.mu.Unlock()
	if err != nil {
		return nil, err
	}
	return &stubInput{s: s, sink: sink}, nil
}

func (s *stubSynth) Close() error {
	s.mu.Lock()
	s.closed = true
	s.mu.Unlock()
	return nil
}

type stubInput struct {
	s    *stubSynth
	sink func(provider.TTSAudio)
}

func (in *stubInput) Push(text string, last bool) error {
	in.s.mu.Lock()
	if text != "" {
		in.s.pushed = append(in.s.pushed, text)
	}
	pushErr := in.s.pushErr
	streamErr := in.s.streamErr
	pcm := in.s.pcmOut
	in.s.mu.Unlock()

	if pushErr != nil {
		return pushErr
	}
	if streamErr != nil {
		in.sink(provider.TTSAudio{Final: true, Err: streamErr})
		return nil
	}
	if len(pcm) > 0 && text != "" {
		in.sink(provider.TTSAudio{First: true, PCM: pcm})
	}
	if last {
		in.sink(provider.TTSAudio{Final: true})
	}
	return nil
}

func TestFallbackSynthWarm402TripsCircuitBreakerAndUsesFallback(t *testing.T) {
	primary := &stubSynth{warmErr: errors.New("cartesia: ws: handshake failed: 402 Payment Required: quota_exceeded")}
	fallback := &stubSynth{pcmOut: []int16{1, 2, 3}}

	fb := NewFallback("cartesia", primary, "deepgram", fallback, nil).
		WithCaps("cartesia/sonic-3", "deepgram/aura-asteria-en")
	now := time.Now()
	fb.now = func() time.Time { return now }

	if got := fb.ActiveCap(); got != "cartesia/sonic-3" {
		t.Fatalf("ActiveCap before Warm = %q, want cartesia/sonic-3", got)
	}
	if err := fb.Warm(context.Background()); err != nil {
		t.Fatalf("Warm should succeed via fallback, got %v", err)
	}
	if got := fb.ActiveCap(); got != "deepgram/aura-asteria-en" {
		t.Fatalf("ActiveCap after 402 failover = %q, want deepgram/aura-asteria-en", got)
	}
	if primary.warmCalls != 1 || fallback.warmCalls != 1 {
		t.Fatalf("warm calls = primary:%d fallback:%d, want 1/1", primary.warmCalls, fallback.warmCalls)
	}

	var gotPCM []int16
	var gotFinal bool
	in, err := fb.Open(context.Background(), provider.TTSRequest{}, func(a provider.TTSAudio) {
		gotPCM = append(gotPCM, a.PCM...)
		if a.Final {
			gotFinal = true
		}
	})
	if err != nil {
		t.Fatalf("Open failed: %v", err)
	}
	if err := in.Push("Hello world", true); err != nil {
		t.Fatalf("Push failed: %v", err)
	}
	// Primary should not have been called because Warm tripped permanent cooldown.
	if primary.openCalls != 0 || fallback.openCalls != 1 {
		t.Fatalf("open calls = primary:%d fallback:%d, want 0/1", primary.openCalls, fallback.openCalls)
	}
	if len(gotPCM) != 3 || !gotFinal {
		t.Fatalf("audio = pcm:%v final:%v, want [1 2 3] / true", gotPCM, gotFinal)
	}

	// After permanent cooldown expires, primary is retried.
	now = now.Add(permanentCooldown + time.Second)
	primary.openErr = nil
	primary.pcmOut = []int16{9}
	in2, err := fb.Open(context.Background(), provider.TTSRequest{}, func(provider.TTSAudio) {})
	if err != nil {
		t.Fatalf("Open after cooldown failed: %v", err)
	}
	_ = in2.Push("Recovered", true)
	if primary.openCalls != 1 {
		t.Fatalf("expected primary retry after cooldown, openCalls=%d", primary.openCalls)
	}
}

func TestFallbackSynthStreamErrorBeforeAudioReplaysChunks(t *testing.T) {
	primary := &stubSynth{streamErr: errors.New("402 quota_exceeded")}
	fallback := &stubSynth{pcmOut: []int16{7, 8}}

	fb := NewFallback("cartesia", primary, "deepgram", fallback, nil)
	var gotPCM []int16
	var gotErr error
	var gotFinal bool
	in, err := fb.Open(context.Background(), provider.TTSRequest{}, func(a provider.TTSAudio) {
		if a.Err != nil {
			gotErr = a.Err
		}
		gotPCM = append(gotPCM, a.PCM...)
		if a.Final {
			gotFinal = true
		}
	})
	if err != nil {
		t.Fatalf("Open failed: %v", err)
	}
	if err := in.Push("First sentence.", true); err != nil {
		t.Fatalf("Push failed: %v", err)
	}
	if gotErr != nil {
		t.Fatalf("expected error to be absorbed by failover, got %v", gotErr)
	}
	if len(gotPCM) != 2 || !gotFinal {
		t.Fatalf("expected fallback audio [7 8] + final, got pcm=%v final=%v", gotPCM, gotFinal)
	}
	if len(fallback.pushed) != 1 || fallback.pushed[0] != "First sentence." {
		t.Fatalf("fallback pushed = %v, want [First sentence.]", fallback.pushed)
	}
}
