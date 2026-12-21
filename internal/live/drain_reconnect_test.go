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
	resCh       chan provider.ASRResult
}

func (a *stubASR) Results() <-chan provider.ASRResult {
	a.mu.Lock()
	defer a.mu.Unlock()
	if a.resCh != nil {
		return a.resCh
	}
	return nil
}
func (a *stubASR) Finalize(_ context.Context) error { return nil }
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
	// TryAcquireCall atomically registers the call with activeWg, so Drain()
	// must wait for release() even before RunTransportCall begins.
	release, ok := srv.TryAcquireCall()
	if !ok {
		t.Fatal("TryAcquireCall should succeed before drain")
	}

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

	release()

	if err := <-done; err != nil {
		t.Fatalf("Drain returned error when call finished cleanly: %v", err)
	}

	// Case 2: active call hangs past drain deadline -> Drain cancels it and returns context.DeadlineExceeded.
	srv2, err := New(Config{
		Experiment: experiment.Default(),
		NewASR:     func(_ context.Context) (ASR, error) { return &stubASR{}, nil },
	})
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	rel2, ok := srv2.TryAcquireCall()
	if !ok {
		t.Fatal("TryAcquireCall should succeed on srv2")
	}
	stuckCtx, stuckCancel := context.WithCancel(context.Background())
	srv2.callsMu.Lock()
	srv2.callCancels[2] = stuckCancel
	srv2.callsMu.Unlock()

	var cancelled atomic.Bool
	go func() {
		<-stuckCtx.Done()
		cancelled.Store(true)
		srv2.callsMu.Lock()
		delete(srv2.callCancels, 2)
		srv2.callsMu.Unlock()
		rel2()
	}()

	shortCtx, shortCancel := context.WithTimeout(context.Background(), 40*time.Millisecond)
	defer shortCancel()
	if err := srv2.Drain(shortCtx); !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("Drain with stuck call = %v, want context.DeadlineExceeded", err)
	}
	if !cancelled.Load() {
		t.Fatal("expected Drain timeout to cancel stuck call context")
	}
}

func TestIngesterBackgroundReconnectDoesNotStallFeedAndReplaysContiguousAudio(t *testing.T) {
	first := &stubASR{failPush: true}
	reconnected := &stubASR{}
	dialGate := make(chan struct{})
	var dials atomic.Int32

	srv, err := New(Config{
		Experiment: experiment.Default(),
		NewASR: func(_ context.Context) (ASR, error) {
			n := dials.Add(1)
			if n == 1 {
				<-dialGate
				return nil, errors.New("transient dial error")
			}
			return reconnected, nil
		},
	})
	if err != nil {
		t.Fatalf("New: %v", err)
	}

	sw := newSwitchableASR(first)
	asrRing := audio.NewRing(asrReplayMaxSamples, 0)
	// Seed 1000 samples (not a multiple of 512) prior to disconnect.
	seed := make([]int16, 1000)
	for i := range seed {
		seed[i] = int16(i + 1)
	}
	asrRing.Write(seed)

	in := &callIngester{
		srv:     srv,
		send:    func(any) {},
		asr:     sw,
		curLang: "en-US",
		clk:     clock.NewAnchored(),
		log:     slog.New(slog.NewTextHandler(io.Discard, nil)),
		asrRing: asrRing,
	}

	// First feed fails ASR Push and must trigger background reconnect WITHOUT blocking.
	start := time.Now()
	pkt := make([]int16, 320)
	if err := in.feed(context.Background(), pkt); err != nil {
		t.Fatalf("feed failed unexpectedly: %v", err)
	}
	if time.Since(start) > 50*time.Millisecond {
		t.Fatalf("feed blocked for %v during ASR reconnect", time.Since(start))
	}

	// Feed a second packet while redial is still blocked: clock & asrRing must keep advancing.
	if err := in.feed(context.Background(), pkt); err != nil {
		t.Fatalf("second feed failed during background reconnect: %v", err)
	}
	if in.clk.NowSamples() != 640 {
		t.Fatalf("clock = %d, want 640 (clock must advance while reconnecting)", in.clk.NowSamples())
	}

	// Unblock dial and wait for background reconnect to finish.
	close(dialGate)
	in.waitASRReconnect()

	if dials.Load() != 2 {
		t.Fatalf("dials = %d, want 2 (1 transient fail + 1 success)", dials.Load())
	}
	if in.asrReconnects != 1 {
		t.Fatalf("asrReconnects = %d, want 1", in.asrReconnects)
	}
	reconnected.mu.Lock()
	pushedBytes := reconnected.pushedBytes
	reconnected.mu.Unlock()
	// Expect 1000 seeded + 640 fed samples = 1640 samples (3280 bytes) replayed contiguously.
	wantBytes := (1000 + 640) * 2
	if pushedBytes != wantBytes {
		t.Fatalf("reconnected ASR got %d bytes, want %d bytes", pushedBytes, wantBytes)
	}
	// switchableASR.Swap closes the previous ASR in a background goroutine.
	deadline := time.Now().Add(500 * time.Millisecond)
	var closed bool
	for time.Now().Before(deadline) {
		first.mu.Lock()
		closed = first.closed
		first.mu.Unlock()
		if closed {
			break
		}
		time.Sleep(5 * time.Millisecond)
	}
	if !closed {
		t.Fatal("expected old ASR to be closed after Swap")
	}
}

func TestIngesterReconnectsWhenASRResultsChannelCloses(t *testing.T) {
	resCh := make(chan provider.ASRResult)
	first := &stubASR{resCh: resCh}
	reconnected := &stubASR{}
	var dials atomic.Int32

	srv, err := New(Config{
		Experiment: experiment.Default(),
		NewASR: func(_ context.Context) (ASR, error) {
			dials.Add(1)
			return reconnected, nil
		},
	})
	if err != nil {
		t.Fatalf("New: %v", err)
	}

	sw := newSwitchableASR(first)
	in := &callIngester{
		srv:     srv,
		send:    func(any) {},
		asr:     sw,
		curLang: "en-US",
		clk:     clock.NewAnchored(),
		log:     slog.New(slog.NewTextHandler(io.Discard, nil)),
		asrRing: audio.NewRing(asrReplayMaxSamples, 0),
	}
	sw.SetOnDisconnect(func() {
		in.triggerASRReconnect(context.Background())
	})

	// Close the active ASR Results channel (simulating server-side stream close with no write error).
	close(resCh)

	deadline := time.Now().Add(2 * time.Second)
	for time.Now().Before(deadline) {
		if dials.Load() >= 1 && !in.isReconnectingASR() {
			break
		}
		time.Sleep(10 * time.Millisecond)
	}
	in.waitASRReconnect()
	if dials.Load() != 1 || in.asrReconnects != 1 {
		t.Fatalf("expected reconnect on Results close: dials=%d reconnects=%d", dials.Load(), in.asrReconnects)
	}
}

func TestIngesterFallsBackToSecondaryASRProviderAfterPrimaryExhausted(t *testing.T) {
	var primaryDials, fallbackDials atomic.Int32
	fallbackASR := &stubASR{}

	srv, err := New(Config{
		Experiment: experiment.Default(),
		NewASRWithLang: func(_ context.Context, _ string) (ASR, error) {
			primaryDials.Add(1)
			return nil, errors.New("primary down")
		},
		NewFallbackASRWithLang: func(_ context.Context, _ string) (ASR, error) {
			fallbackDials.Add(1)
			return fallbackASR, nil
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
		asrRing: audio.NewRing(asrReplayMaxSamples, 0),
	}
	in.triggerASRReconnect(context.Background())
	in.waitASRReconnect()

	if primaryDials.Load() != maxASRReconnectAttempts {
		t.Fatalf("primaryDials = %d, want %d", primaryDials.Load(), maxASRReconnectAttempts)
	}
	if fallbackDials.Load() != 1 {
		t.Fatalf("fallbackDials = %d, want 1", fallbackDials.Load())
	}
	if err := in.asrReconnectFailure(); err != nil {
		t.Fatalf("unexpected reconnect error after fallback succeeded: %v", err)
	}
	if in.asrReconnects != 1 {
		t.Fatalf("asrReconnects = %d, want 1", in.asrReconnects)
	}
}

func TestIngesterReconnectASRFailsAfterMaxAttemptsWithoutFallback(t *testing.T) {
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
	in.triggerASRReconnect(context.Background())
	in.waitASRReconnect()
	if in.asrReconnectFailure() == nil {
		t.Fatal("expected asrReconnectFailure after max attempts")
	}
	if dials.Load() != maxASRReconnectAttempts {
		t.Fatalf("dials = %d, want %d", dials.Load(), maxASRReconnectAttempts)
	}
}
