package ws

import (
	"context"
	"errors"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
	"time"
)

func startEchoWSServer(t *testing.T, dials *atomic.Int32) *httptest.Server {
	t.Helper()
	var up Upgrader
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		c, err := up.Accept(w, r)
		if err != nil {
			return
		}
		if dials != nil {
			dials.Add(1)
		}
		defer c.Close()
		for {
			op, data, err := c.ReadMessage()
			if err != nil {
				return
			}
			if op == OpText {
				_ = c.WriteText(string(data))
			}
		}
	}))
	t.Cleanup(srv.Close)
	return srv
}

func TestPoolWarmAcquireAndReplenish(t *testing.T) {
	var dials atomic.Int32
	srv := startEchoWSServer(t, &dials)
	wsURL := "ws" + strings.TrimPrefix(srv.URL, "http")

	pool := NewPool(PoolConfig{
		Dial: func(ctx context.Context) (*Conn, error) {
			return Dial(ctx, wsURL, nil)
		},
		Size:       2,
		MaxIdleAge: 30 * time.Second,
	})
	defer pool.Close()

	if err := pool.Warm(context.Background()); err != nil {
		t.Fatalf("Warm failed: %v", err)
	}
	// Wait briefly for async top-up to Size=2.
	deadline := time.Now().Add(2 * time.Second)
	for pool.Len() < 2 && time.Now().Before(deadline) {
		time.Sleep(10 * time.Millisecond)
	}
	if pool.Len() != 2 {
		t.Fatalf("pool.Len() = %d, want 2", pool.Len())
	}

	c1, err := pool.Acquire(context.Background())
	if err != nil {
		t.Fatalf("Acquire failed: %v", err)
	}
	defer c1.Close()

	if err := c1.WriteText("ping"); err != nil {
		t.Fatalf("WriteText failed: %v", err)
	}
	_, msg, err := c1.ReadMessage()
	if err != nil || string(msg) != "ping" {
		t.Fatalf("ReadMessage = %q, %v", string(msg), err)
	}

	// Pool should replenish back to Size=2 in the background.
	deadline = time.Now().Add(2 * time.Second)
	for pool.Len() < 2 && time.Now().Before(deadline) {
		time.Sleep(10 * time.Millisecond)
	}
	if pool.Len() != 2 {
		t.Fatalf("pool did not replenish: Len() = %d, want 2", pool.Len())
	}
}

func TestPoolWarmPropagatesDialError(t *testing.T) {
	want := errors.New("402 payment required")
	pool := NewPool(PoolConfig{
		Dial: func(context.Context) (*Conn, error) {
			return nil, want
		},
		Size: 2,
	})
	defer pool.Close()

	if err := pool.Warm(context.Background()); !errors.Is(err, want) {
		t.Fatalf("Warm err = %v, want %v", err, want)
	}
}

func TestPoolEvictsExpiredIdleConnections(t *testing.T) {
	srv := startEchoWSServer(t, nil)
	wsURL := "ws" + strings.TrimPrefix(srv.URL, "http")

	now := time.Now()
	pool := NewPool(PoolConfig{
		Dial: func(ctx context.Context) (*Conn, error) {
			return Dial(ctx, wsURL, nil)
		},
		Size:       1,
		MaxIdleAge: 10 * time.Second,
		Now:        func() time.Time { return now },
	})
	defer pool.Close()

	if err := pool.Warm(context.Background()); err != nil {
		t.Fatalf("Warm failed: %v", err)
	}
	if pool.Len() != 1 {
		t.Fatalf("pool.Len() = %d, want 1", pool.Len())
	}

	// Advance clock past MaxIdleAge; maintainOnce must evict the stale conn.
	now = now.Add(11 * time.Second)
	pool.maintainOnce()
	if pool.Len() != 0 {
		t.Fatalf("expired conn not evicted: Len() = %d", pool.Len())
	}
}
