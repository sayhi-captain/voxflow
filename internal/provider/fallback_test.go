package provider

import (
	"context"
	"errors"
	"net/http"
	"sync/atomic"
	"testing"
	"time"
)

type stubLLM struct {
	capStr   string
	warmErr  error
	genFn    func(ctx context.Context, req LLMRequest, sink func(LLMChunk)) error
	genCalls atomic.Int32
}

func (s *stubLLM) ActiveCap() string          { return s.capStr }
func (s *stubLLM) Warm(context.Context) error { return s.warmErr }
func (s *stubLLM) Generate(ctx context.Context, req LLMRequest, sink func(LLMChunk)) error {
	s.genCalls.Add(1)
	if s.genFn != nil {
		return s.genFn(ctx, req, sink)
	}
	sink(LLMChunk{Text: "ok", Final: true})
	return nil
}

func TestCircuitBreakerPermanentAndRecovery(t *testing.T) {
	now := time.Unix(1_700_000_000, 0)
	cb := NewCircuitBreaker(CircuitBreakerConfig{
		Component:         "llm",
		PrimaryName:       "primary",
		FallbackName:      "backup",
		TransientCooldown: 30 * time.Second,
		PermanentCooldown: 1 * time.Hour,
		Now:               func() time.Time { return now },
	})
	cb.SetCaps("primary/m1", "backup/m2")

	if cb.PrimaryDegraded() {
		t.Fatal("fresh breaker should not be degraded")
	}
	if got := cb.ActiveCap("", ""); got != "primary/m1" {
		t.Fatalf("ActiveCap = %q, want primary/m1", got)
	}

	// Permanent 402 error triggers the 1h cooldown.
	cb.Trip(context.Background(), "generate", &HTTPStatusError{Provider: "primary", StatusCode: http.StatusPaymentRequired, Message: "quota"})
	if !cb.PrimaryDegraded() {
		t.Fatal("breaker should be degraded after 402")
	}
	if got := cb.ActiveCap("", ""); got != "backup/m2" {
		t.Fatalf("ActiveCap while degraded = %q, want backup/m2", got)
	}

	now = now.Add(30 * time.Minute)
	if !cb.PrimaryDegraded() {
		t.Fatal("breaker should stay degraded within permanent cooldown")
	}

	now = now.Add(31 * time.Minute)
	if cb.PrimaryDegraded() {
		t.Fatal("breaker should allow primary probe after cooldown")
	}
	cb.MarkPrimaryHealthy(context.Background())
	if got := cb.ActiveCap("", ""); got != "primary/m1" {
		t.Fatalf("ActiveCap after recovery = %q, want primary/m1", got)
	}
}

func TestFallbackLLMNilFallbackPassthrough(t *testing.T) {
	p := &stubLLM{capStr: "openai/gpt-4o-mini"}
	fb := NewFallbackLLM("openai", p, "", nil, nil).WithCaps("openai/gpt-4o-mini", "")

	if fb.HasFallback() {
		t.Fatal("HasFallback() = true, want false")
	}
	var got string
	if err := fb.Generate(context.Background(), LLMRequest{}, func(c LLMChunk) { got += c.Text }); err != nil {
		t.Fatalf("Generate error: %v", err)
	}
	if got != "ok" {
		t.Fatalf("got %q, want ok", got)
	}
	if p.genCalls.Load() != 1 {
		t.Fatalf("primary calls = %d, want 1", p.genCalls.Load())
	}
}

func TestFallbackLLMPreTokenFailoverAndCooldown(t *testing.T) {
	p := &stubLLM{
		capStr: "primary/m1",
		genFn: func(_ context.Context, _ LLMRequest, sink func(LLMChunk)) error {
			sink(LLMChunk{Err: &HTTPStatusError{Provider: "primary", StatusCode: 503, Message: "unavailable"}})
			return nil
		},
	}
	b := &stubLLM{
		capStr: "backup/m2",
		genFn: func(_ context.Context, _ LLMRequest, sink func(LLMChunk)) error {
			sink(LLMChunk{Text: "from-backup", Final: true})
			return nil
		},
	}

	fb := NewFallbackLLM("primary", p, "backup", b, nil).
		WithCaps("primary/m1", "backup/m2").
		WithCooldowns(time.Minute, time.Hour)

	if !fb.HasFallback() {
		t.Fatal("HasFallback() = false, want true")
	}

	// Turn 1: primary emits pre-token error -> transparent failover to backup.
	var text1 string
	if err := fb.Generate(context.Background(), LLMRequest{}, func(c LLMChunk) {
		if c.Err != nil {
			t.Fatalf("unexpected chunk err after failover: %v", c.Err)
		}
		text1 += c.Text
	}); err != nil {
		t.Fatalf("Generate turn 1 error: %v", err)
	}
	if text1 != "from-backup" {
		t.Fatalf("turn 1 text = %q, want from-backup", text1)
	}
	if fb.ActiveCap() != "backup/m2" {
		t.Fatalf("ActiveCap = %q, want backup/m2", fb.ActiveCap())
	}

	// Turn 2 during cooldown: goes straight to backup without calling primary again.
	var text2 string
	if err := fb.Generate(context.Background(), LLMRequest{}, func(c LLMChunk) { text2 += c.Text }); err != nil {
		t.Fatalf("Generate turn 2 error: %v", err)
	}
	if text2 != "from-backup" {
		t.Fatalf("turn 2 text = %q, want from-backup", text2)
	}
	if p.genCalls.Load() != 1 {
		t.Fatalf("primary calls = %d, want 1 (bypassed during cooldown)", p.genCalls.Load())
	}
	if b.genCalls.Load() != 2 {
		t.Fatalf("backup calls = %d, want 2", b.genCalls.Load())
	}
}

func TestIsPermanentError(t *testing.T) {
	if !IsPermanentError(&HTTPStatusError{StatusCode: 402}) {
		t.Fatal("402 should be permanent")
	}
	if !IsPermanentError(errors.New("quota_exceeded")) {
		t.Fatal("quota_exceeded should be permanent")
	}
	if IsPermanentError(&HTTPStatusError{StatusCode: 503}) {
		t.Fatal("503 should be transient")
	}
}
