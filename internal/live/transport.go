package live

import (
	"context"
	"crypto/subtle"
	"net/http"
	"net/url"
	"strings"
	"sync"
	"time"

	"github.com/sayhi-captain/voxflow/internal/session"
)

// CallTransport abstracts the bidirectional media & control channel for one
// live voice call (WebSocket, Pion WebRTC, Twilio Media Streams). The kernel
// side always exchanges 16 kHz mono PCM16; transports negotiating another wire
// rate are wrapped with WithWireRates.
type CallTransport interface {
	RemoteAddr() string
	TransportName() string
	// SendJSON enqueues a JSON control/transcript/event message without blocking.
	SendJSON(data []byte)
	// SendAudio enqueues one 20 ms 16 kHz mono PCM16 agent audio frame without blocking.
	SendAudio(frame []int16)
	// OnPlayoutControl applies transport-level duck/resume/flush controls.
	OnPlayoutControl(ctrl session.PlayoutControl)
	// OnNewGeneration notifies the transport when a new agent TTS generation starts.
	OnNewGeneration(genID uint64)
	// ReadLoop blocks until ctx is done, the peer disconnects, or onControl returns true.
	ReadLoop(ctx context.Context, onAudio func(pcm []int16) error, onControl func(data []byte) bool) error
	// Close closes the underlying transport connection.
	Close()
}

// AuthorizeBearer checks strictly the Authorization: Bearer <token> header
// using constant-time comparison (never accepting ?token= query parameters).
func (s *Server) AuthorizeBearer(r *http.Request) bool {
	if s.cfg.Token == "" {
		return true
	}
	if auth := strings.TrimSpace(r.Header.Get("Authorization")); len(auth) > 7 && strings.EqualFold(auth[:7], "Bearer ") {
		tok := strings.TrimSpace(auth[7:])
		if subtle.ConstantTimeCompare([]byte(tok), []byte(s.cfg.Token)) == 1 {
			return true
		}
	}
	return false
}

// AuthorizeRequest checks Authorization: Bearer <token> or ?token= (required
// by browser WebSocket clients that cannot set custom headers) against Server's
// configured Token using constant-time comparison.
func (s *Server) AuthorizeRequest(r *http.Request) bool {
	if s.AuthorizeBearer(r) {
		return true
	}
	return subtle.ConstantTimeCompare([]byte(r.URL.Query().Get("token")), []byte(s.cfg.Token)) == 1
}

// CheckOrigin verifies that a browser Origin header is permitted (matching
// ws.Upgrader's same-origin default when Config.CheckOrigin is nil).
func (s *Server) CheckOrigin(r *http.Request) bool {
	if s.cfg.CheckOrigin != nil {
		return s.cfg.CheckOrigin(r)
	}
	o := r.Header.Get("Origin")
	if o == "" {
		return true
	}
	u, err := url.Parse(o)
	return err == nil && strings.EqualFold(u.Host, r.Host)
}

// ResolveLanguage returns a validated language from ?lang= or DefaultLanguage.
func (s *Server) ResolveLanguage(r *http.Request) string {
	lang := strings.TrimSpace(r.URL.Query().Get("lang"))
	if !isValidLanguage(lang) {
		return s.cfg.DefaultLanguage
	}
	return lang
}

// IsDraining reports whether the server is shutting down and rejecting new calls.
func (s *Server) IsDraining() bool {
	return s.draining.Load()
}

// StartDrain marks the server as draining so health checks return 503 and new
// WebSocket / WebRTC call attempts are rejected immediately.
func (s *Server) StartDrain() {
	s.drainMu.Lock()
	s.draining.Store(true)
	s.drainMu.Unlock()
}

// Drain marks the server as draining and waits for all active calls to finish
// until ctx expires. If ctx expires with calls still active, those calls are
// cancelled and Drain waits briefly for their cleanup to complete.
func (s *Server) Drain(ctx context.Context) error {
	s.StartDrain()
	done := make(chan struct{})
	go func() {
		s.activeWg.Wait()
		close(done)
	}()
	select {
	case <-done:
		return nil
	case <-ctx.Done():
		s.callsMu.Lock()
		for _, cancel := range s.callCancels {
			cancel()
		}
		s.callsMu.Unlock()
		select {
		case <-done:
		case <-time.After(2 * time.Second):
		}
		return ctx.Err()
	}
}

// TryAcquireCall reserves a concurrent call slot and registers the call with
// activeWg atomically under drainMu so Drain() cannot race with newly accepted
// calls. The caller must invoke the returned release function exactly once
// when the call ends. Returns ok=false when draining or at MaxCalls capacity.
func (s *Server) TryAcquireCall() (release func(), ok bool) {
	s.drainMu.Lock()
	defer s.drainMu.Unlock()
	if s.draining.Load() {
		return nil, false
	}
	select {
	case s.sem <- struct{}{}:
		s.activeWg.Add(1)
		var once sync.Once
		return func() {
			once.Do(func() {
				s.activeWg.Done()
				<-s.sem
			})
		}, true
	default:
		return nil, false
	}
}
