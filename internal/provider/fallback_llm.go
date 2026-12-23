package provider

import (
	"context"
	"log/slog"
	"sync"
	"time"
)

// FallbackLLM wraps a primary LLM with an optional secondary fallback LLM
// backed by the shared CircuitBreaker. When fallback is nil, all calls pass
// straight through to primary while preserving the uniform fallback interface.
type FallbackLLM struct {
	primary  LLM
	fallback LLM
	cb       *CircuitBreaker
}

var _ LLM = (*FallbackLLM)(nil)

// NewFallbackLLM returns a FallbackLLM. fallback may be nil when no backup
// LLM is configured yet.
func NewFallbackLLM(primaryName string, primary LLM, fallbackName string, fallback LLM, log *slog.Logger) *FallbackLLM {
	return &FallbackLLM{
		primary:  primary,
		fallback: fallback,
		cb: NewCircuitBreaker(CircuitBreakerConfig{
			Component:    "llm",
			PrimaryName:  primaryName,
			FallbackName: fallbackName,
			Log:          log,
		}),
	}
}

// WithCaps sets the primary and fallback capability labels for ActiveCap.
func (f *FallbackLLM) WithCaps(primaryCap, fallbackCap string) *FallbackLLM {
	f.cb.SetCaps(primaryCap, fallbackCap)
	return f
}

// WithCooldowns overrides the transient and permanent cooldown windows.
func (f *FallbackLLM) WithCooldowns(transient, permanent time.Duration) *FallbackLLM {
	f.cb.SetCooldowns(transient, permanent)
	return f
}

// HasFallback reports whether a secondary LLM is configured.
func (f *FallbackLLM) HasFallback() bool { return f.fallback != nil }

// ActiveCap returns the currently active LLM capability label.
func (f *FallbackLLM) ActiveCap() string {
	var pLive, fbLive string
	if ac, ok := f.primary.(interface{ ActiveCap() string }); ok {
		pLive = ac.ActiveCap()
	}
	if f.fallback != nil {
		if ac, ok := f.fallback.(interface{ ActiveCap() string }); ok {
			fbLive = ac.ActiveCap()
		}
	}
	return f.cb.ActiveCap(pLive, fbLive)
}

func warmLLMIfSupported(ctx context.Context, l LLM) error {
	if l == nil {
		return nil
	}
	if w, ok := l.(interface{ Warm(context.Context) error }); ok {
		return w.Warm(ctx)
	}
	return nil
}

// Warm pre-warms the primary LLM, failing over to fallback if configured and
// primary warmup fails.
func (f *FallbackLLM) Warm(ctx context.Context) error {
	if f.fallback == nil {
		return warmLLMIfSupported(ctx, f.primary)
	}
	if f.cb.PrimaryDegraded() {
		return warmLLMIfSupported(ctx, f.fallback)
	}
	if err := warmLLMIfSupported(ctx, f.primary); err != nil {
		if ctx.Err() != nil {
			return err
		}
		f.cb.Trip(ctx, "warm", err)
		return warmLLMIfSupported(ctx, f.fallback)
	}
	f.cb.MarkPrimaryHealthy(ctx)
	return nil
}

// Generate routes to primary (or fallback while primary is in cooldown).
// If primary fails before emitting any content delta or tool call, it trips
// the circuit breaker and transparently retries the request on fallback.
func (f *FallbackLLM) Generate(ctx context.Context, req LLMRequest, sink func(LLMChunk)) error {
	if f.fallback == nil {
		return f.primary.Generate(ctx, req, sink)
	}
	if f.cb.PrimaryDegraded() {
		return f.fallback.Generate(ctx, req, sink)
	}

	var (
		mu        sync.Mutex
		tokenSeen bool
		switched  bool
	)
	wrappedSink := func(c LLMChunk) {
		mu.Lock()
		if switched {
			mu.Unlock()
			return
		}
		if c.Err != nil {
			seen := tokenSeen
			if !seen && ctx.Err() == nil {
				switched = true
				mu.Unlock()
				f.cb.Trip(ctx, "stream", c.Err)
				if err := f.fallback.Generate(ctx, req, sink); err != nil {
					if ctx.Err() == nil {
						sink(LLMChunk{Err: err})
					}
				}
				return
			}
			mu.Unlock()
			if ctx.Err() == nil {
				f.cb.Trip(ctx, "stream", c.Err)
			}
			sink(c)
			return
		}
		if c.Text != "" || len(c.ToolCalls) > 0 {
			first := !tokenSeen
			tokenSeen = true
			mu.Unlock()
			if first {
				f.cb.MarkPrimaryHealthy(ctx)
			}
			sink(c)
			return
		}
		mu.Unlock()
		sink(c)
	}

	if err := f.primary.Generate(ctx, req, wrappedSink); err != nil {
		if ctx.Err() != nil {
			return err
		}
		f.cb.Trip(ctx, "generate", err)
		return f.fallback.Generate(ctx, req, sink)
	}
	return nil
}
