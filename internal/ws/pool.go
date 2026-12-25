package ws

import (
	"context"
	"errors"
	"sync"
	"time"
)

const (
	defaultPoolSize       = 2
	defaultPoolMaxIdleAge = 45 * time.Second
	defaultPoolDialBudget = 10 * time.Second
)

// PoolConfig configures a pre-warmed WebSocket connection pool.
type PoolConfig struct {
	// Dial opens a single new WebSocket connection (required).
	Dial func(ctx context.Context) (*Conn, error)
	// Size is the target number of idle pre-warmed connections (default 2).
	Size int
	// MaxIdleAge evicts idle connections older than this duration (default 45s).
	MaxIdleAge time.Duration
	// KeepAlive optionally runs KeepAliveFn on idle connections at this interval.
	KeepAlive time.Duration
	// KeepAliveFn sends a protocol-level keepalive on an idle connection.
	// If it returns an error, the connection is closed and evicted.
	KeepAliveFn func(*Conn) error
	// Now overrides time.Now in tests.
	Now func() time.Time
}

type pooledConn struct {
	conn      *Conn
	createdAt time.Time
}

// Pool maintains a small set of pre-warmed, ready-to-use WebSocket connections
// so callers avoid per-turn TLS and WebSocket handshake latency.
type Pool struct {
	cfg    PoolConfig
	now    func() time.Time
	ctx    context.Context
	cancel context.CancelFunc
	wg     sync.WaitGroup

	mu        sync.Mutex
	idle      []pooledConn
	refilling int
	closed    bool
	started   bool
}

// NewPool creates a WebSocket pool. No network activity occurs until Warm or
// Acquire is called.
func NewPool(cfg PoolConfig) *Pool {
	if cfg.Size <= 0 {
		cfg.Size = defaultPoolSize
	}
	if cfg.MaxIdleAge <= 0 {
		cfg.MaxIdleAge = defaultPoolMaxIdleAge
	}
	nowFn := cfg.Now
	if nowFn == nil {
		nowFn = time.Now
	}
	ctx, cancel := context.WithCancel(context.Background())
	return &Pool{
		cfg:    cfg,
		now:    nowFn,
		ctx:    ctx,
		cancel: cancel,
	}
}

// Warm ensures at least one fresh idle connection is available in the pool.
// If the pool is empty, Warm dials one connection synchronously using ctx so
// callers (such as startup health probes or failover wrappers) observe dial
// errors immediately, then asynchronously tops up the pool to Size.
func (p *Pool) Warm(ctx context.Context) error {
	if p.cfg.Dial == nil {
		return errors.New("ws: pool Dial function is nil")
	}
	p.mu.Lock()
	if p.closed {
		p.mu.Unlock()
		return errors.New("ws: pool closed")
	}
	p.ensureMaintainerLocked() //nolint:contextcheck // pool maintenance is scoped to pool lifetime p.ctx
	p.evictExpiredLocked()
	if len(p.idle) > 0 {
		p.scheduleRefillLocked() //nolint:contextcheck // background refill is scoped to pool lifetime p.ctx
		p.mu.Unlock()
		return nil
	}
	p.mu.Unlock()

	conn, err := p.cfg.Dial(ctx)
	if err != nil {
		return err
	}
	p.putOrClose(conn)

	p.mu.Lock()
	p.scheduleRefillLocked() //nolint:contextcheck // background refill is scoped to pool lifetime p.ctx
	p.mu.Unlock()
	return nil
}

// Acquire returns a fresh pre-warmed connection from the pool (LIFO) and
// triggers an asynchronous background refill. If no idle connection is ready,
// Acquire dials one directly using ctx.
func (p *Pool) Acquire(ctx context.Context) (*Conn, error) {
	if p.cfg.Dial == nil {
		return nil, errors.New("ws: pool Dial function is nil")
	}
	p.mu.Lock()
	if p.closed {
		p.mu.Unlock()
		return nil, errors.New("ws: pool closed")
	}
	p.ensureMaintainerLocked() //nolint:contextcheck // pool maintenance is scoped to pool lifetime p.ctx
	p.evictExpiredLocked()
	var conn *Conn
	if n := len(p.idle); n > 0 {
		conn = p.idle[n-1].conn
		p.idle = p.idle[:n-1]
	}
	p.scheduleRefillLocked() //nolint:contextcheck // background refill is scoped to pool lifetime p.ctx
	p.mu.Unlock()

	if conn != nil {
		return conn, nil
	}
	return p.cfg.Dial(ctx)
}

// Len returns the current number of idle connections in the pool.
func (p *Pool) Len() int {
	p.mu.Lock()
	defer p.mu.Unlock()
	return len(p.idle)
}

// Close stops background refill/keepalive goroutines and closes all idle
// connections. Connections already acquired by callers are unaffected.
func (p *Pool) Close() error {
	p.mu.Lock()
	if p.closed {
		p.mu.Unlock()
		return nil
	}
	p.closed = true
	conns := p.idle
	p.idle = nil
	p.mu.Unlock()

	p.cancel()
	p.wg.Wait()

	var errs []error
	for _, pc := range conns {
		if err := pc.conn.Close(); err != nil {
			errs = append(errs, err)
		}
	}
	return errors.Join(errs...)
}

func (p *Pool) putOrClose(conn *Conn) {
	p.mu.Lock()
	if p.closed || len(p.idle) >= p.cfg.Size {
		p.mu.Unlock()
		_ = conn.Close()
		return
	}
	p.idle = append(p.idle, pooledConn{conn: conn, createdAt: p.now()})
	p.mu.Unlock()
}

func (p *Pool) evictExpiredLocked() {
	if len(p.idle) == 0 {
		return
	}
	now := p.now()
	nowWall := now.Round(0)
	kept := p.idle[:0]
	for _, pc := range p.idle {
		// Check both monotonic and wall-clock age so connections created before
		// host/VM suspend (where CLOCK_MONOTONIC freezes) are evicted on wakeup.
		if now.Sub(pc.createdAt) >= p.cfg.MaxIdleAge || nowWall.Sub(pc.createdAt.Round(0)) >= p.cfg.MaxIdleAge {
			_ = pc.conn.Close()
			continue
		}
		kept = append(kept, pc)
	}
	p.idle = kept
}

func (p *Pool) scheduleRefillLocked() {
	if p.closed {
		return
	}
	need := p.cfg.Size - len(p.idle) - p.refilling
	for i := 0; i < need; i++ {
		p.refilling++
		p.wg.Add(1)
		go p.refillOne()
	}
}

func (p *Pool) refillOne() {
	defer p.wg.Done()
	defer func() {
		p.mu.Lock()
		p.refilling--
		p.mu.Unlock()
	}()

	dctx, cancel := context.WithTimeout(p.ctx, defaultPoolDialBudget)
	defer cancel()
	conn, err := p.cfg.Dial(dctx)
	if err != nil {
		return
	}
	p.putOrClose(conn)
}

func (p *Pool) ensureMaintainerLocked() {
	if p.started || p.closed {
		return
	}
	interval := p.cfg.KeepAlive
	if interval <= 0 {
		interval = p.cfg.MaxIdleAge / 2
	}
	if interval <= 0 {
		return
	}
	p.started = true
	p.wg.Add(1)
	go p.maintainLoop(interval)
}

func (p *Pool) maintainLoop(interval time.Duration) {
	defer p.wg.Done()
	t := time.NewTicker(interval)
	defer t.Stop()
	for {
		select {
		case <-p.ctx.Done():
			return
		case <-t.C:
			p.maintainOnce()
		}
	}
}

func (p *Pool) maintainOnce() {
	p.mu.Lock()
	if p.closed {
		p.mu.Unlock()
		return
	}
	p.evictExpiredLocked()
	if p.cfg.KeepAliveFn == nil || len(p.idle) == 0 {
		p.mu.Unlock()
		return
	}
	// Check at most len(p.idle) connections one at a time so remaining idle
	// connections stay available to concurrent Acquire calls instead of
	// forcing cold dials during keepalive sweeps.
	checks := len(p.idle)
	p.mu.Unlock()

	for i := 0; i < checks; i++ {
		p.mu.Lock()
		if p.closed || len(p.idle) == 0 {
			p.mu.Unlock()
			return
		}
		// Pop from the oldest slot (FIFO) and return healthy connections to the
		// back so each sweep visits every idle connection once.
		pc := p.idle[0]
		copy(p.idle, p.idle[1:])
		p.idle = p.idle[:len(p.idle)-1]
		p.mu.Unlock()

		if err := p.cfg.KeepAliveFn(pc.conn); err != nil {
			_ = pc.conn.Close()
			p.mu.Lock()
			p.scheduleRefillLocked()
			p.mu.Unlock()
			continue
		}

		p.mu.Lock()
		if p.closed || len(p.idle) >= p.cfg.Size {
			p.mu.Unlock()
			_ = pc.conn.Close()
			continue
		}
		p.idle = append(p.idle, pc)
		p.mu.Unlock()
	}
}
