package provider

import (
	"errors"
	"net/http"
	"strings"
	"sync"
	"time"
)

// ErrPoolExhausted is returned when every slot in a QuotaPool is either at its
// in-flight concurrency limit or currently cooling down after upstream errors.
var ErrPoolExhausted = errors.New("provider: quota pool exhausted")

// QuotaSlotConfig describes one upstream API credential/endpoint slot inside a QuotaPool.
type QuotaSlotConfig[T any] struct {
	Name        string
	Value       T
	MaxInflight int // 0 means unlimited
}

// QuotaPoolConfig configures a concurrency-safe upstream quota pool.
type QuotaPoolConfig struct {
	TransientCooldown time.Duration
	PermanentCooldown time.Duration
	Now               func() time.Time
}

type quotaSlot[T any] struct {
	name                string
	value               T
	maxInflight         int
	inflight            int
	cooldownUntil       time.Time
	consecutiveFailures int
}

// QuotaLease represents an acquired upstream provider slot. Callers must call
// Release once the stream or RPC finishes (passing the terminal error, if any).
type QuotaLease[T any] struct {
	pool     *QuotaPool[T]
	idx      int
	value    T
	name     string
	released bool
	mu       sync.Mutex
}

// Value returns the underlying provider client or credential bound to this lease.
func (l *QuotaLease[T]) Value() T { return l.value }

// Name returns the slot label for logging and metrics.
func (l *QuotaLease[T]) Name() string { return l.name }

// Release returns the slot to the pool and updates cooldown state on rate-limit
// or upstream failure. Safe to call multiple times (only the first call acts).
func (l *QuotaLease[T]) Release(err error) {
	l.mu.Lock()
	if l.released {
		l.mu.Unlock()
		return
	}
	l.released = true
	l.mu.Unlock()
	l.pool.release(l.idx, err)
}

// QuotaPool distributes concurrent streams across multiple upstream API keys
// or regional endpoints using least-inflight routing, per-slot concurrency
// caps, and automatic exponential cooldowns on 429 / 402 / 5xx errors.
type QuotaPool[T any] struct {
	transientCooldown time.Duration
	permanentCooldown time.Duration
	now               func() time.Time

	mu    sync.Mutex
	slots []quotaSlot[T]
}

// NewQuotaPool constructs a QuotaPool from one or more configured slots.
func NewQuotaPool[T any](cfg QuotaPoolConfig, slots ...QuotaSlotConfig[T]) (*QuotaPool[T], error) {
	if len(slots) == 0 {
		return nil, errors.New("provider: quota pool requires at least one slot")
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
	built := make([]quotaSlot[T], len(slots))
	for i, s := range slots {
		name := strings.TrimSpace(s.Name)
		if name == "" {
			name = "slot"
		}
		built[i] = quotaSlot[T]{
			name:        name,
			value:       s.Value,
			maxInflight: s.MaxInflight,
		}
	}
	return &QuotaPool[T]{
		transientCooldown: tc,
		permanentCooldown: pc,
		now:               nowFn,
		slots:             built,
	}, nil
}

// Acquire picks the healthy slot with the lowest current in-flight count that
// is below its MaxInflight cap. Returns ErrPoolExhausted if no slot is eligible.
func (p *QuotaPool[T]) Acquire() (*QuotaLease[T], error) {
	p.mu.Lock()
	defer p.mu.Unlock()

	now := p.now()
	best := -1
	for i := range p.slots {
		s := &p.slots[i]
		if !s.cooldownUntil.IsZero() && now.Before(s.cooldownUntil) {
			continue
		}
		if s.maxInflight > 0 && s.inflight >= s.maxInflight {
			continue
		}
		if best == -1 || s.inflight < p.slots[best].inflight {
			best = i
		}
	}
	if best == -1 {
		return nil, ErrPoolExhausted
	}
	p.slots[best].inflight++
	return &QuotaLease[T]{
		pool:  p,
		idx:   best,
		value: p.slots[best].value,
		name:  p.slots[best].name,
	}, nil
}

// InflightTotal returns the aggregate active streams across all pool slots.
func (p *QuotaPool[T]) InflightTotal() int {
	p.mu.Lock()
	defer p.mu.Unlock()
	total := 0
	for i := range p.slots {
		total += p.slots[i].inflight
	}
	return total
}

func (p *QuotaPool[T]) release(idx int, err error) {
	p.mu.Lock()
	defer p.mu.Unlock()
	s := &p.slots[idx]
	if s.inflight > 0 {
		s.inflight--
	}
	if err == nil {
		s.consecutiveFailures = 0
		s.cooldownUntil = time.Time{}
		return
	}
	if !shouldCooldownSlot(err) {
		return
	}
	base := p.transientCooldown
	capDur := DefaultMaxTransientCooldown
	if IsPermanentError(err) {
		base = p.permanentCooldown
		capDur = DefaultMaxPermanentCooldown
	}
	dur := BackoffDuration(base, capDur, s.consecutiveFailures)
	s.consecutiveFailures++
	s.cooldownUntil = p.now().Add(dur)
}

func shouldCooldownSlot(err error) bool {
	if IsPermanentError(err) {
		return true
	}
	var sc httpStatusCoder
	if errors.As(err, &sc) {
		code := sc.HTTPStatus()
		return code == http.StatusTooManyRequests || code >= http.StatusInternalServerError
	}
	msg := strings.ToLower(err.Error())
	for _, tok := range []string{
		"429",
		"too many requests",
		"rate limit",
		"concurrent",
		"capacity",
		"overloaded",
		"503",
		"service unavailable",
	} {
		if strings.Contains(msg, tok) {
			return true
		}
	}
	return false
}
