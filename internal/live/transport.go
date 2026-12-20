package live

import (
	"context"
	"crypto/subtle"
	"net/http"
	"strings"
	"sync"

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

// AuthorizeRequest checks ?token= against Server's configured Token.
func (s *Server) AuthorizeRequest(r *http.Request) bool {
	if s.cfg.Token == "" {
		return true
	}
	return subtle.ConstantTimeCompare([]byte(r.URL.Query().Get("token")), []byte(s.cfg.Token)) == 1
}

// ResolveLanguage returns a validated language from ?lang= or DefaultLanguage.
func (s *Server) ResolveLanguage(r *http.Request) string {
	lang := strings.TrimSpace(r.URL.Query().Get("lang"))
	if !isValidLanguage(lang) {
		return s.cfg.DefaultLanguage
	}
	return lang
}

// TryAcquireCall reserves a concurrent call slot. The caller must invoke the
// returned release function exactly once when the call ends.
func (s *Server) TryAcquireCall() (release func(), ok bool) {
	select {
	case s.sem <- struct{}{}:
		var once sync.Once
		return func() { once.Do(func() { <-s.sem }) }, true
	default:
		return nil, false
	}
}
