package ttsreg

import (
	"context"
	"errors"
	"net/http"
	"sync"
	"testing"
	"time"

	"github.com/sayhi-captain/voxflow/internal/provider"
)

type stubSynth struct {
	mu           sync.Mutex
	warmErr      error
	openErr      error
	openDelay    time.Duration
	openAsyncErr error // if set, fired in a goroutine before Open returns
	pushErr      error
	streamErr    error
	warmCalls    int
	openCalls    int
	pushed       []string
	pcmOut       []int16
	closed       bool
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
	delay := s.openDelay
	asyncErr := s.openAsyncErr
	s.mu.Unlock()
	if delay > 0 {
		time.Sleep(delay)
	}
	if err != nil {
		return nil, err
	}
	if asyncErr != nil {
		go sink(provider.TTSAudio{Final: true, Err: asyncErr})
		time.Sleep(5 * time.Millisecond)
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
	primary := &stubSynth{warmErr: &provider.HTTPStatusError{Provider: "cartesia", StatusCode: http.StatusPaymentRequired, Message: "quota_exceeded"}}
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
	primary := &stubSynth{streamErr: &provider.HTTPStatusError{Provider: "cartesia", StatusCode: http.StatusPaymentRequired, Message: "quota_exceeded"}}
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

func TestFallbackSynthOpenWaitsForInFlightFailover(t *testing.T) {
	// Primary emits an async error before Open returns, triggering failover
	// while fallback.Open takes 40 ms. Open must wait for failover to finish
	// instead of seeing fi.active == nil and returning a spurious error.
	primary := &stubSynth{openAsyncErr: errors.New("connection reset")}
	fallback := &stubSynth{openDelay: 40 * time.Millisecond, pcmOut: []int16{4, 5}}

	fb := NewFallback("cartesia", primary, "deepgram", fallback, nil)
	var mu sync.Mutex
	var gotPCM []int16
	in, err := fb.Open(context.Background(), provider.TTSRequest{}, func(a provider.TTSAudio) {
		mu.Lock()
		gotPCM = append(gotPCM, a.PCM...)
		mu.Unlock()
	})
	if err != nil {
		t.Fatalf("Open returned spurious error during concurrent failover: %v", err)
	}
	if err := in.Push("Hello after failover", true); err != nil {
		t.Fatalf("Push failed: %v", err)
	}
	mu.Lock()
	defer mu.Unlock()
	if len(gotPCM) != 2 {
		t.Fatalf("gotPCM = %v, want [4 5]", gotPCM)
	}
}

func TestIsPermanentTTSErrorTypedAndNoNumericFalsePositives(t *testing.T) {
	cases := []struct {
		name string
		err  error
		want bool
	}{
		{"nil", nil, false},
		{"typed_401", &provider.HTTPStatusError{Provider: "p", StatusCode: 401}, true},
		{"typed_402", &provider.HTTPStatusError{Provider: "p", StatusCode: 402}, true},
		{"typed_403", &provider.HTTPStatusError{Provider: "p", StatusCode: 403}, true},
		{"typed_500", &provider.HTTPStatusError{Provider: "p", StatusCode: 500, Message: "internal"}, false},
		{"typed_429", &provider.HTTPStatusError{Provider: "p", StatusCode: 429, Message: "rate limit"}, false},
		{"byte_count_401_not_permanent", errors.New("short write: wrote 401 bytes"), false},
		{"port_403_not_permanent", errors.New("dial tcp 10.0.0.1:4030: i/o timeout"), false},
		{"quota_phrase", errors.New("upstream error: quota_exceeded"), true},
		{"payment_required_phrase", errors.New("handshake failed: Payment Required"), true},
	}
	for _, tc := range cases {
		if got := isPermanentTTSError(tc.err); got != tc.want {
			t.Errorf("%s: isPermanentTTSError(%v) = %v, want %v", tc.name, tc.err, got, tc.want)
		}
	}
}

func TestFallbackSynthHalfOpenCapStabilityAndExponentialBackoff(t *testing.T) {
	err402 := &provider.HTTPStatusError{Provider: "cartesia", StatusCode: http.StatusPaymentRequired, Message: "quota_exceeded"}
	primary := &stubSynth{warmErr: err402}
	fallback := &stubSynth{pcmOut: []int16{1, 2}}

	fb := NewFallback("cartesia", primary, "deepgram", fallback, nil).
		WithCaps("cartesia/sonic-3", "deepgram/aura-asteria-en")
	now := time.Date(2026, 12, 22, 11, 0, 0, 0, time.UTC)
	fb.now = func() time.Time { return now }

	// 1st 402 failure -> 1h cooldown.
	if err := fb.Warm(context.Background()); err != nil {
		t.Fatalf("Warm 1 failed: %v", err)
	}
	if got := fb.ActiveCap(); got != "deepgram/aura-asteria-en" {
		t.Fatalf("ActiveCap after 1st 402 = %q, want fallback", got)
	}

	// After 1h cooldown expires (half-open), ActiveCap must STILL stay fallback until a probe succeeds.
	now = now.Add(permanentCooldown + time.Second)
	if got := fb.ActiveCap(); got != "deepgram/aura-asteria-en" {
		t.Fatalf("ActiveCap during half-open = %q, want fallback (no drift)", got)
	}

	// 2nd consecutive 402 failure -> exponential backoff (2h cooldown).
	if err := fb.Warm(context.Background()); err != nil {
		t.Fatalf("Warm 2 failed: %v", err)
	}
	if primary.warmCalls != 2 {
		t.Fatalf("primary.warmCalls = %d, want 2", primary.warmCalls)
	}
	// Still in 2h cooldown at +90m: must NOT probe primary.
	now = now.Add(90 * time.Minute)
	if err := fb.Warm(context.Background()); err != nil {
		t.Fatalf("Warm during 2h cooldown failed: %v", err)
	}
	if primary.warmCalls != 2 {
		t.Fatalf("expected no primary probe during 2h backoff, warmCalls=%d", primary.warmCalls)
	}

	// Once past 2h and primary succeeds, ActiveCap recovers to primary.
	now = now.Add(35 * time.Minute)
	primary.warmErr = nil
	if err := fb.Warm(context.Background()); err != nil {
		t.Fatalf("Warm recovery failed: %v", err)
	}
	if got := fb.ActiveCap(); got != "cartesia/sonic-3" {
		t.Fatalf("ActiveCap after recovery = %q, want primary", got)
	}
}

type langWarmStubSynth struct {
	stubSynth
	warmLangCalls [][]string
}

func (s *langWarmStubSynth) WarmLanguages(_ context.Context, langs []string) error {
	s.mu.Lock()
	s.warmCalls++
	s.warmLangCalls = append(s.warmLangCalls, append([]string(nil), langs...))
	err := s.warmErr
	s.mu.Unlock()
	return err
}

func TestFallbackSynthWarmLanguagesDelegatesAndFailsOver(t *testing.T) {
	primary := &stubSynth{warmErr: &provider.HTTPStatusError{Provider: "cartesia", StatusCode: http.StatusPaymentRequired, Message: "quota_exceeded"}}
	fallback := &langWarmStubSynth{}

	fb := NewFallback("cartesia", primary, "deepgram", fallback, nil)
	if err := fb.WarmLanguages(context.Background(), []string{"zh", "en"}); err != nil {
		t.Fatalf("WarmLanguages should fail over cleanly, got %v", err)
	}
	if primary.warmCalls != 1 {
		t.Fatalf("primary.warmCalls = %d, want 1", primary.warmCalls)
	}
	if len(fallback.warmLangCalls) != 1 || len(fallback.warmLangCalls[0]) != 2 || fallback.warmLangCalls[0][0] != "zh" || fallback.warmLangCalls[0][1] != "en" {
		t.Fatalf("fallback.warmLangCalls = %v, want [[zh en]]", fallback.warmLangCalls)
	}
}
