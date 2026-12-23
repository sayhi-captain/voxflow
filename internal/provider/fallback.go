package provider

import (
	"context"
	"errors"
	"log/slog"
	"net/http"
	"strings"
	"sync"
	"time"
)

// Default circuit-breaker cooldown bounds for transient and permanent provider errors.
const (
	DefaultTransientCooldown    = 30 * time.Second
	DefaultMaxTransientCooldown = 5 * time.Minute
	DefaultPermanentCooldown    = 1 * time.Hour
	DefaultMaxPermanentCooldown = 24 * time.Hour
)

type httpStatusCoder interface {
	HTTPStatus() int
}

// IsPermanentError reports whether err represents a non-transient vendor error
// (authentication, billing/quota exhaustion, forbidden) that warrants a long
// circuit-breaker cooldown before re-probing the primary provider.
func IsPermanentError(err error) bool {
	if err == nil {
		return false
	}
	var sc httpStatusCoder
	if errors.As(err, &sc) {
		switch sc.HTTPStatus() {
		case http.StatusUnauthorized, http.StatusPaymentRequired, http.StatusForbidden:
			return true
		default:
			return false
		}
	}
	msg := strings.ToLower(err.Error())
	for _, tok := range []string{
		"payment required",
		"quota_exceeded",
		"credits limit",
		"insufficient_quota",
		"unauthorized",
		"forbidden",
		"invalid api key",
	} {
		if strings.Contains(msg, tok) {
			return true
		}
	}
	return false
}

// BackoffDuration computes exponential backoff capped at capDur.
func BackoffDuration(base, capDur time.Duration, priorFailures int) time.Duration {
	if capDur < base {
		capDur = base
	}
	shift := priorFailures
	if shift < 0 {
		shift = 0
	}
	if shift > 4 {
		shift = 4
	}
	d := base << shift
	if d > capDur || d <= 0 {
		return capDur
	}
	return d
}

// CircuitBreakerConfig configures a shared primary->fallback circuit breaker
// for any third-party provider modality (ASR, LLM, TTS).
type CircuitBreakerConfig struct {
	Component         string // e.g. "tts", "asr", "llm"
	PrimaryName       string
	PrimaryCap        string
	FallbackName      string
	FallbackCap       string
	TransientCooldown time.Duration
	PermanentCooldown time.Duration
	Log               *slog.Logger
	Now               func() time.Time
}

// CircuitBreaker tracks primary health, exponential cooldowns, and active
// capability reporting across third-party provider fallbacks.
type CircuitBreaker struct {
	component         string
	primaryName       string
	primaryCap        string
	fallbackName      string
	fallbackCap       string
	log               *slog.Logger
	now               func() time.Time
	transientCooldown time.Duration
	permanentCooldown time.Duration

	mu                  sync.Mutex
	primaryTripped      bool
	primaryDegradedTill time.Time
	consecutiveFailures int
}

// NewCircuitBreaker constructs a CircuitBreaker with sensible defaults.
func NewCircuitBreaker(cfg CircuitBreakerConfig) *CircuitBreaker {
	comp := strings.TrimSpace(cfg.Component)
	if comp == "" {
		comp = "provider"
	}
	pCap := cfg.PrimaryCap
	if pCap == "" {
		pCap = cfg.PrimaryName
	}
	fCap := cfg.FallbackCap
	if fCap == "" {
		fCap = cfg.FallbackName
	}
	tc := cfg.TransientCooldown
	if tc <= 0 {
		tc = DefaultTransientCooldown
	}
	pc := cfg.PermanentCooldown
	if pc <= 0 {
		pc = DefaultPermanentCooldown
	}
	nowFn := cfg.Now
	if nowFn == nil {
		nowFn = time.Now
	}
	return &CircuitBreaker{
		component:         comp,
		primaryName:       cfg.PrimaryName,
		primaryCap:        pCap,
		fallbackName:      cfg.FallbackName,
		fallbackCap:       fCap,
		log:               cfg.Log,
		now:               nowFn,
		transientCooldown: tc,
		permanentCooldown: pc,
	}
}

// SetCaps updates the static primary and fallback capability labels.
func (cb *CircuitBreaker) SetCaps(primaryCap, fallbackCap string) {
	cb.mu.Lock()
	if primaryCap != "" {
		cb.primaryCap = primaryCap
	}
	if fallbackCap != "" {
		cb.fallbackCap = fallbackCap
	}
	cb.mu.Unlock()
}

// SetCooldowns overrides the transient and permanent cooldown windows.
func (cb *CircuitBreaker) SetCooldowns(transient, permanent time.Duration) {
	cb.mu.Lock()
	if transient > 0 {
		cb.transientCooldown = transient
	}
	if permanent > 0 {
		cb.permanentCooldown = permanent
	}
	cb.mu.Unlock()
}

// SetNow overrides the clock function (for unit tests).
func (cb *CircuitBreaker) SetNow(now func() time.Time) {
	if now == nil {
		return
	}
	cb.mu.Lock()
	cb.now = now
	cb.mu.Unlock()
}

// PrimaryDegraded reports whether the primary is currently inside its cooldown window.
func (cb *CircuitBreaker) PrimaryDegraded() bool {
	cb.mu.Lock()
	defer cb.mu.Unlock()
	return !cb.primaryDegradedTill.IsZero() && cb.now().Before(cb.primaryDegradedTill)
}

// Tripped reports whether the primary is currently tripped (either open or half-open).
func (cb *CircuitBreaker) Tripped() bool {
	cb.mu.Lock()
	defer cb.mu.Unlock()
	return cb.primaryTripped
}

// ActiveCap returns the currently active capability label, preferring live
// provider labels when non-empty.
func (cb *CircuitBreaker) ActiveCap(primaryLive, fallbackLive string) string {
	cb.mu.Lock()
	tripped := cb.primaryTripped
	pCap := cb.primaryCap
	fCap := cb.fallbackCap
	cb.mu.Unlock()
	if tripped {
		if fallbackLive != "" {
			return fallbackLive
		}
		return fCap
	}
	if primaryLive != "" {
		return primaryLive
	}
	return pCap
}

// Trip marks the primary degraded with exponential backoff based on whether
// err is transient or permanent.
func (cb *CircuitBreaker) Trip(ctx context.Context, stage string, err error) {
	permanent := IsPermanentError(err)

	cb.mu.Lock()
	base := cb.transientCooldown
	capDur := DefaultMaxTransientCooldown
	if base <= 0 {
		base = DefaultTransientCooldown
	}
	if permanent {
		base = cb.permanentCooldown
		capDur = DefaultMaxPermanentCooldown
		if base <= 0 {
			base = DefaultPermanentCooldown
		}
	}
	now := cb.now()
	alreadyInCooldown := !cb.primaryDegradedTill.IsZero() && now.Before(cb.primaryDegradedTill)
	cooldown := BackoffDuration(base, capDur, cb.consecutiveFailures)
	cb.consecutiveFailures++
	failures := cb.consecutiveFailures
	cb.primaryTripped = true
	cb.primaryDegradedTill = now.Add(cooldown)
	cb.mu.Unlock()

	if cb.log != nil && !alreadyInCooldown {
		cb.log.LogAttrs(ctx, slog.LevelWarn, "provider_fallback_activated",
			slog.String("component", cb.component),
			slog.String("primary", cb.primaryName),
			slog.String("fallback", cb.fallbackName),
			slog.String("stage", stage),
			slog.Bool("permanent_err", permanent),
			slog.Int("consecutive_failures", failures),
			slog.Int64("cooldown_sec", int64(cooldown.Seconds())),
			slog.String("err", err.Error()),
		)
	}
}

// MarkPrimaryHealthy resets the breaker after a primary call succeeds.
func (cb *CircuitBreaker) MarkPrimaryHealthy(ctx context.Context) {
	cb.mu.Lock()
	wasTripped := cb.primaryTripped
	cb.primaryTripped = false
	cb.primaryDegradedTill = time.Time{}
	cb.consecutiveFailures = 0
	pCap := cb.primaryCap
	cb.mu.Unlock()

	if wasTripped && cb.log != nil {
		cb.log.LogAttrs(ctx, slog.LevelInfo, "provider_primary_recovered",
			slog.String("component", cb.component),
			slog.String("primary", cb.primaryName),
			slog.String("active_cap", pCap),
		)
	}
}
