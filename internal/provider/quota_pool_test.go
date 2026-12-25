package provider

import (
	"errors"
	"net/http"
	"sync"
	"testing"
	"time"
)

type stubStatusErr struct {
	code int
	msg  string
}

func (e stubStatusErr) Error() string   { return e.msg }
func (e stubStatusErr) HTTPStatus() int { return e.code }

func TestQuotaPoolLeastInflightAndCap(t *testing.T) {
	pool, err := NewQuotaPool(QuotaPoolConfig{},
		QuotaSlotConfig[string]{Name: "key-a", Value: "A", MaxInflight: 2},
		QuotaSlotConfig[string]{Name: "key-b", Value: "B", MaxInflight: 1},
	)
	if err != nil {
		t.Fatal(err)
	}

	l1, err := pool.Acquire()
	if err != nil || l1.Value() != "A" {
		t.Fatalf("l1 = %v err=%v", l1, err)
	}
	l2, err := pool.Acquire()
	if err != nil || l2.Value() != "B" {
		t.Fatalf("l2 = %v err=%v (expected least-inflight B)", l2, err)
	}
	l3, err := pool.Acquire()
	if err != nil || l3.Value() != "A" {
		t.Fatalf("l3 = %v err=%v (expected remaining capacity on A)", l3, err)
	}
	if _, err := pool.Acquire(); !errors.Is(err, ErrPoolExhausted) {
		t.Fatalf("expected ErrPoolExhausted, got %v", err)
	}
	if pool.InflightTotal() != 3 {
		t.Fatalf("inflight = %d, want 3", pool.InflightTotal())
	}

	// Release is idempotent.
	l2.Release(nil)
	l2.Release(nil)
	if pool.InflightTotal() != 2 {
		t.Fatalf("inflight after double release = %d, want 2", pool.InflightTotal())
	}
	l1.Release(nil)
	l3.Release(nil)
	if pool.InflightTotal() != 0 {
		t.Fatalf("inflight after full release = %d, want 0", pool.InflightTotal())
	}
}

func TestQuotaPoolCooldownOn429And402(t *testing.T) {
	now := time.Date(2026, 1, 1, 0, 0, 0, 0, time.UTC)
	pool, err := NewQuotaPool(QuotaPoolConfig{
		TransientCooldown: 10 * time.Second,
		PermanentCooldown: 1 * time.Hour,
		Now:               func() time.Time { return now },
	},
		QuotaSlotConfig[string]{Name: "key-1", Value: "k1"},
		QuotaSlotConfig[string]{Name: "key-2", Value: "k2"},
	)
	if err != nil {
		t.Fatal(err)
	}

	// Trip key-1 with HTTP 429; next acquire must route to key-2.
	l1, err := pool.Acquire()
	if err != nil || l1.Value() != "k1" {
		t.Fatalf("l1 = %v err=%v", l1, err)
	}
	l1.Release(stubStatusErr{code: http.StatusTooManyRequests, msg: "429 too many requests"})

	l2, err := pool.Acquire()
	if err != nil || l2.Value() != "k2" {
		t.Fatalf("expected k2 while k1 cooling down, got %v err=%v", l2, err)
	}
	// Trip key-2 with HTTP 402 (permanent); pool should now be exhausted.
	l2.Release(stubStatusErr{code: http.StatusPaymentRequired, msg: "payment required"})
	if _, err := pool.Acquire(); !errors.Is(err, ErrPoolExhausted) {
		t.Fatalf("expected ErrPoolExhausted, got %v", err)
	}

	// After 11s, key-1 recovers while key-2 stays cooled down for 1h.
	now = now.Add(11 * time.Second)
	l3, err := pool.Acquire()
	if err != nil || l3.Value() != "k1" {
		t.Fatalf("expected k1 recovered, got %v err=%v", l3, err)
	}
	l3.Release(nil)
}

func TestQuotaPoolConcurrentRace(t *testing.T) {
	pool, err := NewQuotaPool(QuotaPoolConfig{},
		QuotaSlotConfig[int]{Name: "s1", Value: 1, MaxInflight: 8},
		QuotaSlotConfig[int]{Name: "s2", Value: 2, MaxInflight: 8},
	)
	if err != nil {
		t.Fatal(err)
	}
	var wg sync.WaitGroup
	for g := 0; g < 16; g++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := 0; i < 50; i++ {
				lease, err := pool.Acquire()
				if err != nil {
					continue
				}
				lease.Release(nil)
			}
		}()
	}
	wg.Wait()
	if pool.InflightTotal() != 0 {
		t.Fatalf("leaked inflight = %d", pool.InflightTotal())
	}
}
