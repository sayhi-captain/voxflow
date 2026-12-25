package live

import (
	"context"
	"errors"
	"strings"
	"sync"

	"github.com/sayhi-captain/voxflow/internal/provider"
)

func isValidLanguage(s string) bool {
	if s == "multi" {
		return true
	}
	if strings.Contains(s, ",") {
		items := strings.Split(s, ",")
		if len(items) == 0 || len(items) > 8 {
			return false
		}
		for _, item := range items {
			item = strings.TrimSpace(item)
			if item == "" || item == "multi" || !isValidSingleLanguage(item) {
				return false
			}
		}
		return true
	}
	return isValidSingleLanguage(s)
}

func isValidSingleLanguage(s string) bool {
	if len(s) < 2 || len(s) > 12 {
		return false
	}
	parts := strings.Split(s, "-")
	if len(parts) > 2 {
		return false
	}
	for i, p := range parts {
		if len(p) < 2 || len(p) > 5 {
			return false
		}
		for j := 0; j < len(p); j++ {
			ch := p[j]
			isLetter := (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z')
			isDigit := ch >= '0' && ch <= '9'
			if !isLetter && (i != 1 || !isDigit) {
				return false
			}
		}
	}
	return true
}

func (s *Server) openASR(ctx context.Context, lang string) (ASR, error) {
	if s.cfg.NewASRWithLang != nil {
		return s.cfg.NewASRWithLang(ctx, lang)
	}
	if s.cfg.NewASR != nil {
		return s.cfg.NewASR(ctx)
	}
	return nil, errors.New("asr factory not configured")
}

func (s *Server) hasFallbackASR() bool {
	return s.cfg.NewFallbackASRWithLang != nil
}

func (s *Server) openFallbackASR(ctx context.Context, lang string) (ASR, error) {
	if s.cfg.NewFallbackASRWithLang == nil {
		return nil, errors.New("fallback asr factory not configured")
	}
	return s.cfg.NewFallbackASRWithLang(ctx, lang)
}

// switchableASR wraps a live ASR connection so it can be hot-swapped mid-call
// (for example when the user switches recognition language or reconnects)
// without tearing down the session or closing the shared results channel.
type switchableASR struct {
	mu           sync.Mutex
	cur          ASR
	lastErr      error
	closed       bool
	onDisconnect func()
	results      chan provider.ASRResult
	wg           sync.WaitGroup
}

func newSwitchableASR(initial ASR) *switchableASR {
	sw := &switchableASR{
		cur:     initial,
		results: make(chan provider.ASRResult, 256),
	}
	sw.startForwarder(initial)
	return sw
}

// SetOnDisconnect registers a callback invoked when the active ASR stream's
// Results channel closes unexpectedly while switchableASR is still open.
func (sw *switchableASR) SetOnDisconnect(fn func()) {
	sw.mu.Lock()
	sw.onDisconnect = fn
	sw.mu.Unlock()
}

func (sw *switchableASR) startForwarder(a ASR) {
	sw.wg.Add(1)
	go func() {
		defer sw.wg.Done()
		for r := range a.Results() {
			sw.mu.Lock()
			active := !sw.closed && sw.cur == a
			sw.mu.Unlock()
			if !active {
				continue
			}
			sw.results <- r
		}
		sw.mu.Lock()
		unexpected := !sw.closed && sw.cur == a
		if unexpected {
			if e, ok := a.(interface{ Err() error }); ok {
				sw.lastErr = e.Err()
			}
		}
		cb := sw.onDisconnect
		sw.mu.Unlock()
		if unexpected && cb != nil {
			cb()
		}
	}()
}

// LastErr returns the most recent unexpected disconnect error reported by the
// active ASR stream, if it exposes Err() error.
func (sw *switchableASR) LastErr() error {
	sw.mu.Lock()
	defer sw.mu.Unlock()
	return sw.lastErr
}

func (sw *switchableASR) Push(pcm []byte, pts int64) error {
	sw.mu.Lock()
	a := sw.cur
	closed := sw.closed
	sw.mu.Unlock()
	if closed || a == nil {
		return nil
	}
	return a.Push(pcm, pts)
}

func (sw *switchableASR) Finalize(ctx context.Context) error {
	sw.mu.Lock()
	a := sw.cur
	closed := sw.closed
	sw.mu.Unlock()
	if closed || a == nil {
		return nil
	}
	return a.Finalize(ctx)
}

func (sw *switchableASR) Results() <-chan provider.ASRResult { return sw.results }

func (sw *switchableASR) Swap(next ASR) {
	sw.mu.Lock()
	if sw.closed {
		sw.mu.Unlock()
		_ = next.Close()
		return
	}
	prev := sw.cur
	sw.cur = next
	sw.startForwarder(next)
	if prev != nil {
		sw.wg.Add(1)
		go func() {
			defer sw.wg.Done()
			_ = prev.Close()
		}()
	}
	sw.mu.Unlock()
}

func (sw *switchableASR) Close() error {
	sw.mu.Lock()
	if sw.closed {
		sw.mu.Unlock()
		return nil
	}
	sw.closed = true
	cur := sw.cur
	sw.mu.Unlock()
	var err error
	if cur != nil {
		err = cur.Close()
	}
	sw.wg.Wait()
	close(sw.results)
	return err
}
