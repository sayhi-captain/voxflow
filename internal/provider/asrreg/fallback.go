package asrreg

import (
	"context"
	"errors"
	"log/slog"
	"time"

	"github.com/sayhi-captain/voxflow/internal/provider"
)

// DialFunc opens one live ASR recognition stream for the requested language.
type DialFunc func(ctx context.Context, lang string) (Stream, error)

// FallbackDialer wraps a primary ASR dialer with an optional secondary ASR
// dialer backed by the shared provider.CircuitBreaker. When fallback is nil,
// all dials pass straight through to primary.
type FallbackDialer struct {
	primary  DialFunc
	fallback DialFunc
	cb       *provider.CircuitBreaker
}

// NewFallbackDialer constructs a FallbackDialer. fallback may be nil when no
// backup ASR provider is configured.
func NewFallbackDialer(primaryName string, primary DialFunc, fallbackName string, fallback DialFunc, log *slog.Logger) *FallbackDialer {
	return &FallbackDialer{
		primary:  primary,
		fallback: fallback,
		cb: provider.NewCircuitBreaker(provider.CircuitBreakerConfig{
			Component:    "asr",
			PrimaryName:  primaryName,
			FallbackName: fallbackName,
			Log:          log,
		}),
	}
}

// WithCaps sets the primary and fallback capability labels reported by ActiveCap.
func (f *FallbackDialer) WithCaps(primaryCap, fallbackCap string) *FallbackDialer {
	f.cb.SetCaps(primaryCap, fallbackCap)
	return f
}

// WithCooldowns overrides the transient and permanent cooldown windows.
func (f *FallbackDialer) WithCooldowns(transient, permanent time.Duration) *FallbackDialer {
	f.cb.SetCooldowns(transient, permanent)
	return f
}

// HasFallback reports whether a secondary ASR dialer is configured.
func (f *FallbackDialer) HasFallback() bool { return f.fallback != nil }

// ActiveCap returns the currently active ASR capability label.
func (f *FallbackDialer) ActiveCap() string { return f.cb.ActiveCap("", "") }

// Dial opens a live ASR stream on primary (or directly on fallback while
// primary is in cooldown). If primary fails to dial and fallback is configured,
// it trips the shared circuit breaker and immediately dials fallback.
func (f *FallbackDialer) Dial(ctx context.Context, lang string) (Stream, error) {
	if f.primary == nil {
		if f.fallback != nil {
			return f.fallback(ctx, lang)
		}
		return nil, errors.New("asrreg: primary dialer is nil")
	}
	if f.fallback == nil {
		return f.primary(ctx, lang)
	}
	if f.cb.PrimaryDegraded() {
		return f.fallback(ctx, lang)
	}
	st, err := f.primary(ctx, lang)
	if err != nil {
		if ctx.Err() != nil {
			return nil, err
		}
		f.cb.Trip(ctx, "dial", err)
		return f.fallback(ctx, lang)
	}
	f.cb.MarkPrimaryHealthy(ctx)
	return st, nil
}

// DialFallback dials the fallback ASR directly (used by live reconnect when an
// active primary stream drops mid-call) and trips the circuit breaker so new
// calls during cooldown also avoid the degraded primary.
func (f *FallbackDialer) DialFallback(ctx context.Context, lang string) (Stream, error) {
	if f.fallback == nil {
		return nil, errors.New("asrreg: no fallback ASR configured")
	}
	f.cb.Trip(ctx, "stream_drop", errors.New("asr primary stream dropped"))
	return f.fallback(ctx, lang)
}
