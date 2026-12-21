package live

import (
	"context"
	"errors"
	"io"
	"log/slog"
	"regexp"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/sayhi-captain/voxflow/internal/audio"
	"github.com/sayhi-captain/voxflow/internal/clock"
	"github.com/sayhi-captain/voxflow/internal/experiment"
	"github.com/sayhi-captain/voxflow/internal/provider"
)

type stubASR struct {
	mu          sync.Mutex
	failPush    bool
	pushErr     error
	pushedBytes int
	pushCount   int
	closed      bool
}

func (a *stubASR) Results() <-chan provider.ASRResult { return nil }
func (a *stubASR) Finalize(_ context.Context) error   { return nil }
func (a *stubASR) Close() error {
	a.mu.Lock()
	a.closed = true
	a.mu.Unlock()
	return nil
}
func (a *stubASR) Push(pcm []byte, _ int64) error {
	a.mu.Lock()
	defer a.mu.Unlock()
	if a.failPush {
		if a.pushErr != nil {
			return a.pushErr
		}
		return errors.New("asr socket closed")
	}
	a.pushCount++
	a.pushedBytes += len(pcm)
	return nil
}

func TestNewCallUUIDFormatAndUniqueness(t *testing.T) {
	re := regexp.MustCompile(`^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$`)
	seen := make(map[string]struct{}, 128)
	for i := 0; i < 128; i++ {
		u := newCallUUID()
		if !re.MatchString(u) {
			t.Fatalf("newCallUUID() = %q, does not match RFC 4122 v4", u)
		}
		if _, dup := seen[u]; dup {
			t.Fatalf("duplicate UUID generated: %q", u)
		}
		seen[u] = struct{}{}
	}
}

func TestServerDrainRejectsNewCallsAndWaitsForActive(t *testing.T) {
	srv, err := New(Config{
		Experiment: experiment.Default(),
		NewASR:     func(_ context.Context) (ASR, error) { return &stubASR{}, nil },
	})
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	if srv.IsDraining() {
		t.Fatal("new server should not be draining")
	}
	release, ok := srv.TryAcquireCall()
	if !ok {
		t.Fatal("TryAcquireCall should succeed before drain")
	}

	// Register one simulated active call.
	_, callCancel := context.WithCancel(context.Background())
	srv.activeWg.Add(1)
	srv.callsMu.Lock()
	srv.callCancels[1] = callCancel
	srv.callsMu.Unlock()

	srv.StartDrain()
	if !srv.IsDraining() {
		t.Fatal("IsDraining should be true after StartDrain")
	}
	if _, ok := srv.TryAcquireCall(); ok {
		t.Fatal("TryAcquireCall should reject new calls while draining")
	}

	// Case 1: active call finishes before drain deadline -> Drain returns nil.
	done := make(chan error, 1)
	go func() {
		ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
		defer cancel()
		done <- srv.Drain(ctx)
	}()

	time.Sleep(30 * time.Millisecond)
	select {
	case err := <-done:
		t.Fatalf("Drain returned early while call active: %v", err)
	default:
	}

	srv.callsMu.Lock()
	delete(srv.callCancels, 1)
	srv.callsMu.Unlock()
	srv.activeWg.Done()
	release()
	callCancel()

	if err := <-done; err != nil {
		t.Fatalf("Drain returned error when call finished cleanly: %v", err)
	}

	// Case 2: active call hangs past drain deadline -> Drain cancels it and returns context.DeadlineExceeded.
	stuckCtx, stuckCancel := context.WithCancel(context.Background())
	srv.activeWg.Add(1)
	srv.callsMu.Lock()
	srv.callCancels[2] = stuckCancel
	srv.callsMu.Unlock()

	var cancelled atomic.Bool
	go func() {
		<-stuckCtx.Done()
		cancelled.Store(true)
		srv.callsMu.Lock()
		delete(srv.callCancels, 2)
		srv.callsMu.Unlock()
		srv.activeWg.Done()
	}()

	shortCtx, shortCancel := context.WithTimeout(context.Background(), 40*time.Millisecond)
	defer shortCancel()
	if err := srv.Drain(shortCtx); !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("Drain with stuck call = %v, want context.DeadlineExceeded", err)
	}
	if !cancelled.Load() {
		t.Fatal("expected Drain timeout to cancel stuck call context")
	}
}

func TestIngesterReconnectsASRAndReplaysRingBuffer(t *testing.T) {
	first := &stubASR{failPush: true}
	reconnected := &stubASR{}
	var dials atomic.Int32

	srv, err := New(Config{
		Experiment: experiment.Default(),
		NewASR: func(_ context.Context) (ASR, error) {
			n := dials.Add(1)
			if n == 1 {
				return nil, errors.New("transient dial error")
			}
			return reconnected, nil
		},
	})
	if err != nil {
		t.Fatalf("New: %v", err)
	}

	sw := newSwitchableASR(first)
	ring := audio.NewRing(audio.RawRingSamples, 0)
	var ringMu sync.Mutex
	// Populate 1000 samples (62.5 ms) in the ring buffer prior to disconnect.
	seed := make([]int16, 1000)
	for i := range seed {
		seed[i] = int16(i + 1)
	}
	ring.Write(seed)

	in := &callIngester{
		srv:     srv,
		send:    func(any) {},
		asr:     sw,
		curLang: "en-US",
		clk:     clock.NewAnchored(),
		log:     slog.New(slog.NewTextHandler(io.Discard, nil)),
		ring:    ring,
		ringMu:  &ringMu,
	}

	packet := make([]byte, 320*2)
	if err := in.reconnectASR(context.Background(), packet, 1000); err != nil {
		t.Fatalf("reconnectASR failed: %v", err)
	}
	if dials.Load() != 2 {
		t.Fatalf("dials = %d, want 2 (1 transient fail + 1 success)", dials.Load())
	}
	if in.asrReconnects != 1 {
		t.Fatalf("asrReconnects = %d, want 1", in.asrReconnects)
	}
	reconnected.mu.Lock()
	pushedBytes := reconnected.pushedBytes
	pushCount := reconnected.pushCount
	reconnected.mu.Unlock()
	// Expect 1000 replayed samples (2000 bytes) + 320 current packet samples (640 bytes).
	wantBytes := (1000 + 320) * 2
	if pushedBytes != wantBytes || pushCount != 2 {
		t.Fatalf("reconnected ASR got %d bytes in %d pushes, want %d bytes in 2 pushes", pushedBytes, pushCount, wantBytes)
	}
	first.mu.Lock()
	closed := first.closed
	first.mu.Unlock()
	if !closed {
		t.Fatal("expected old ASR to be closed after Swap")
	}
}

func TestIngesterReconnectASRFailsAfterMaxAttempts(t *testing.T) {
	var dials atomic.Int32
	srv, err := New(Config{
		Experiment: experiment.Default(),
		NewASR: func(_ context.Context) (ASR, error) {
			dials.Add(1)
			return nil, errors.New("upstream down")
		},
	})
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	in := &callIngester{
		srv:     srv,
		send:    func(any) {},
		asr:     newSwitchableASR(&stubASR{failPush: true}),
		curLang: "en-US",
		clk:     clock.NewAnchored(),
		log:     slog.New(slog.NewTextHandler(io.Discard, nil)),
	}
	err = in.reconnectASR(context.Background(), make([]byte, 640), 0)
	if err == nil {
		t.Fatal("expected reconnectASR to fail after max attempts")
	}
	if dials.Load() != maxASRReconnectAttempts {
		t.Fatalf("dials = %d, want %d", dials.Load(), maxASRReconnectAttempts)
	}
}
