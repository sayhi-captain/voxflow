package asrreg

import (
	"context"
	"errors"
	"sync/atomic"
	"testing"
	"time"

	"github.com/sayhi-captain/voxflow/internal/provider"
)

type stubASRStream struct{ name string }

func (s *stubASRStream) Push([]byte, int64) error           { return nil }
func (s *stubASRStream) Finalize(context.Context) error     { return nil }
func (s *stubASRStream) Results() <-chan provider.ASRResult { return nil }
func (s *stubASRStream) Err() error                         { return nil }
func (s *stubASRStream) Close() error                       { return nil }

func TestFallbackDialerNilFallbackPassthrough(t *testing.T) {
	var calls atomic.Int32
	d := NewFallbackDialer("deepgram", func(context.Context, string) (Stream, error) {
		calls.Add(1)
		return &stubASRStream{name: "primary"}, nil
	}, "", nil, nil).WithCaps("deepgram/nova-3", "")

	if d.HasFallback() {
		t.Fatal("HasFallback() = true, want false")
	}
	st, err := d.Dial(context.Background(), "en")
	if err != nil {
		t.Fatalf("Dial error: %v", err)
	}
	if st.(*stubASRStream).name != "primary" || calls.Load() != 1 {
		t.Fatalf("expected primary stream once, got %v (calls=%d)", st, calls.Load())
	}
}

func TestFallbackDialerFailoverAndCooldown(t *testing.T) {
	var pCalls, fbCalls atomic.Int32
	d := NewFallbackDialer(
		"deepgram",
		func(context.Context, string) (Stream, error) {
			pCalls.Add(1)
			return nil, errors.New("402 payment required")
		},
		"gladia",
		func(context.Context, string) (Stream, error) {
			fbCalls.Add(1)
			return &stubASRStream{name: "gladia"}, nil
		},
		nil,
	).WithCaps("deepgram/nova-3", "gladia/solaria-3-fast").
		WithCooldowns(time.Minute, time.Hour)

	st1, err := d.Dial(context.Background(), "zh")
	if err != nil {
		t.Fatalf("Dial 1 error: %v", err)
	}
	if st1.(*stubASRStream).name != "gladia" {
		t.Fatalf("Dial 1 got %q, want gladia", st1.(*stubASRStream).name)
	}
	if d.ActiveCap() != "gladia/solaria-3-fast" {
		t.Fatalf("ActiveCap = %q, want gladia/solaria-3-fast", d.ActiveCap())
	}

	// Second dial during cooldown bypasses primary.
	st2, err := d.Dial(context.Background(), "zh")
	if err != nil {
		t.Fatalf("Dial 2 error: %v", err)
	}
	if st2.(*stubASRStream).name != "gladia" {
		t.Fatalf("Dial 2 got %q, want gladia", st2.(*stubASRStream).name)
	}
	if pCalls.Load() != 1 || fbCalls.Load() != 2 {
		t.Fatalf("calls primary=%d fallback=%d, want 1 and 2", pCalls.Load(), fbCalls.Load())
	}
}
