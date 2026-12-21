package deepgram

import (
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"net/url"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/sayhi-captain/voxflow/internal/clock"
	"github.com/sayhi-captain/voxflow/internal/provider"
	"github.com/sayhi-captain/voxflow/internal/ws"
)

const (
	// DefaultTTSURL is Deepgram's streaming WebSocket TTS endpoint.
	DefaultTTSURL = "wss://api.deepgram.com/v1/speak"
	// DefaultTTSModel selects Deepgram Aura-1 (lower cost than Aura-2).
	DefaultTTSModel = "aura-asteria-en"
)

// TTSConfig configures Deepgram WebSocket streaming TTS (/v1/speak).
// Only APIKey is required; Model defaults to DefaultTTSModel ("aura-asteria-en").
type TTSConfig struct {
	APIKey string
	Model  string // e.g. "aura-asteria-en" (Aura-1), "aura-luna-en", "aura-2-thalia-en"
	Voice  string // optional alias for Model when Model is empty or default
	URL    string // default DefaultTTSURL (override in tests)
}

// TTS synthesizes speech via Deepgram's /v1/speak WebSocket API at 16 kHz
// raw linear16 PCM (matching the kernel rate with zero resampling overhead).
// It maintains a pre-warmed WebSocket pool so each turn skips TLS/WS handshake.
type TTS struct {
	cfg  TTSConfig
	pool *ws.Pool
}

var _ provider.StreamingTTS = (*TTS)(nil)

// NewTTS validates cfg, applies defaults, and initializes the WebSocket pool.
func NewTTS(cfg TTSConfig) (*TTS, error) {
	if strings.TrimSpace(cfg.APIKey) == "" {
		return nil, errors.New("deepgram tts: APIKey is required")
	}
	model := strings.TrimSpace(cfg.Model)
	voice := strings.TrimSpace(cfg.Voice)
	if model == "" || (model == DefaultTTSModel && voice != "" && voice != DefaultTTSModel) {
		if voice != "" {
			model = voice
		}
	}
	if model == "" {
		model = DefaultTTSModel
	}
	cfg.Model = model
	if strings.TrimSpace(cfg.URL) == "" {
		cfg.URL = DefaultTTSURL
	}
	t := &TTS{cfg: cfg}
	t.pool = ws.NewPool(ws.PoolConfig{
		Dial:       t.dialConn,
		Size:       2,
		MaxIdleAge: 45 * time.Second,
	})
	return t, nil
}

func (t *TTS) dialConn(ctx context.Context) (*ws.Conn, error) {
	h := http.Header{}
	h.Set("Authorization", "Token "+t.cfg.APIKey)
	conn, err := ws.Dial(ctx, t.dialURL(), h)
	if err != nil {
		return nil, fmt.Errorf("deepgram tts: %w", err)
	}
	return conn, nil
}

// Warm pre-warms the Deepgram TTS WebSocket pool ahead of the first turn.
func (t *TTS) Warm(ctx context.Context) error {
	return t.pool.Warm(ctx)
}

// Close shuts down the WebSocket pool and closes any idle connections.
func (t *TTS) Close() error {
	return t.pool.Close()
}

func (t *TTS) dialURL() string {
	q := url.Values{}
	q.Set("model", t.cfg.Model)
	q.Set("encoding", "linear16")
	q.Set("sample_rate", strconv.Itoa(clock.SampleRate))
	return t.cfg.URL + "?" + q.Encode()
}

type speakChunk struct {
	text string
	last bool
}

type ttsGen struct {
	t    *TTS
	conn *ws.Conn
	ctx  context.Context
	sink func(provider.TTSAudio)

	writeMu   sync.Mutex
	pending   []speakChunk
	audioSeen bool
	retried   bool
	hasText   atomic.Bool
	flushed   atomic.Bool
	closed    atomic.Bool
	done      chan struct{}
	doneOnce  sync.Once
}

func (g *ttsGen) finishDone() {
	g.doneOnce.Do(func() { close(g.done) })
}

// Open acquires a pre-warmed /v1/speak WebSocket for one generation turn so
// barge-in cancellation tears down the stream immediately without cross-turn
// audio bleed while avoiding per-turn handshake latency.
func (t *TTS) Open(ctx context.Context, _ provider.TTSRequest, sink func(provider.TTSAudio)) (provider.TTSInput, error) {
	conn, err := t.pool.Acquire(ctx)
	if err != nil {
		return nil, err
	}
	g := &ttsGen{
		t:    t,
		conn: conn,
		ctx:  ctx,
		sink: sink,
		done: make(chan struct{}),
	}
	go g.readLoop(conn)
	go func() {
		select {
		case <-ctx.Done():
			g.closeSocket()
		case <-g.done:
		}
	}()
	return g, nil
}

// Push streams a text chunk via {"type":"Speak","text":...} and sends
// {"type":"Flush"} when last is true.
func (g *ttsGen) Push(text string, last bool) error {
	if g.ctx.Err() != nil {
		return g.ctx.Err()
	}
	trimmed := strings.TrimSpace(text)
	g.writeMu.Lock()
	defer g.writeMu.Unlock()
	if g.closed.Load() {
		return errors.New("deepgram tts: stream closed")
	}
	if !g.audioSeen {
		g.pending = append(g.pending, speakChunk{text: trimmed, last: last})
	}
	if err := g.writeChunkLocked(g.conn, trimmed, last); err != nil {
		if !g.audioSeen && !g.retried && g.ctx.Err() == nil {
			if rerr := g.retryFreshLocked(); rerr == nil {
				return nil
			}
		}
		return err
	}
	return nil
}

func (g *ttsGen) writeChunkLocked(conn *ws.Conn, trimmed string, last bool) error {
	if trimmed != "" {
		payload, err := json.Marshal(struct {
			Type string `json:"type"`
			Text string `json:"text"`
		}{Type: "Speak", Text: trimmed})
		if err != nil {
			return err
		}
		if err := conn.WriteText(string(payload)); err != nil {
			return fmt.Errorf("deepgram tts: write speak: %w", err)
		}
		g.hasText.Store(true)
	}
	if last {
		if !g.hasText.Load() {
			// Nothing was sent to synthesize; finish cleanly without waiting for Flushed.
			g.closed.Store(true)
			_ = conn.WriteText(`{"type":"Close"}`)
			_ = conn.Close()
			if g.ctx.Err() == nil {
				g.sink(provider.TTSAudio{Final: true})
			}
			return nil
		}
		g.flushed.Store(true)
		if err := conn.WriteText(`{"type":"Flush"}`); err != nil {
			return fmt.Errorf("deepgram tts: write flush: %w", err)
		}
	}
	return nil
}

// retryFreshLocked discards a stale pooled connection that failed before any
// audio was received, dials a fresh WebSocket, replays buffered chunks, and
// starts a new reader goroutine. Caller must hold g.writeMu.
func (g *ttsGen) retryFreshLocked() error {
	if g.retried || g.audioSeen || g.closed.Load() || g.ctx.Err() != nil {
		return errors.New("deepgram tts: retry unavailable")
	}
	g.retried = true
	old := g.conn
	if old != nil {
		_ = old.Close()
	}
	fresh, err := g.t.dialConn(g.ctx)
	if err != nil {
		return err
	}
	g.conn = fresh
	g.hasText.Store(false)
	g.flushed.Store(false)
	for _, ch := range g.pending {
		if err := g.writeChunkLocked(fresh, ch.text, ch.last); err != nil {
			_ = fresh.Close()
			return err
		}
	}
	go g.readLoop(fresh)
	return nil
}

func (g *ttsGen) closeSocket() {
	if g.closed.Swap(true) {
		return
	}
	g.writeMu.Lock()
	if g.conn != nil {
		_ = g.conn.WriteText(`{"type":"Close"}`)
		_ = g.conn.Close()
	}
	g.writeMu.Unlock()
}

type speakServerMsg struct {
	Type        string `json:"type"`
	Description string `json:"description"`
	Message     string `json:"message"`
	ErrMsg      string `json:"err_msg"`
}

func (g *ttsGen) readLoop(conn *ws.Conn) {
	first := true
	var odd []byte
	for {
		op, data, err := conn.ReadMessage()
		if err != nil {
			if g.handleReadErr(conn, err) {
				g.finishDone()
			}
			return
		}
		switch op {
		case ws.OpBinary:
			if len(data) == 0 {
				continue
			}
			var pcm []int16
			pcm, odd = decodeLinear16(odd, data)
			if len(pcm) > 0 && g.ctx.Err() == nil {
				if first {
					g.writeMu.Lock()
					g.audioSeen = true
					g.pending = nil
					g.writeMu.Unlock()
				}
				g.sink(provider.TTSAudio{First: first, PCM: pcm})
				first = false
			}
		case ws.OpText:
			if g.handleTextFrame(data) {
				g.finishDone()
				return
			}
		}
	}
}

// handleReadErr returns true when the generation is terminal (done should be
// closed), or false when a stale pooled connection was transparently retried.
func (g *ttsGen) handleReadErr(conn *ws.Conn, err error) bool {
	if g.closed.Load() || g.ctx.Err() != nil {
		return true
	}

	g.writeMu.Lock()
	if g.conn != conn {
		// Already replaced by a Push-triggered retry; ignore stale reader exit.
		g.writeMu.Unlock()
		return false
	}
	audioSeen := g.audioSeen
	var ce *ws.CloseError
	if errors.As(err, &ce) && ce.Code == ws.CloseNormal && g.flushed.Load() && (audioSeen || !g.hasText.Load()) {
		g.writeMu.Unlock()
		g.sink(provider.TTSAudio{Final: true})
		return true
	}
	if !audioSeen && !g.retried {
		rerr := g.retryFreshLocked()
		g.writeMu.Unlock()
		if rerr == nil {
			return false
		}
	} else {
		g.writeMu.Unlock()
	}

	g.sink(provider.TTSAudio{Final: true, Err: fmt.Errorf("deepgram tts: %w", err)})
	return true
}

func (g *ttsGen) handleTextFrame(data []byte) (done bool) {
	var m speakServerMsg
	if json.Unmarshal(data, &m) != nil {
		return false
	}
	switch m.Type {
	case "Flushed":
		if !g.flushed.Load() {
			return false
		}
		g.closeSocket()
		if g.ctx.Err() == nil {
			g.sink(provider.TTSAudio{Final: true})
		}
		return true
	case "Error":
		g.closeSocket()
		if g.ctx.Err() == nil {
			g.sink(provider.TTSAudio{Final: true, Err: fmt.Errorf("deepgram tts: %s", speakErrorDetail(m, data))})
		}
		return true
	default:
		return false
	}
}

func speakErrorDetail(m speakServerMsg, raw []byte) string {
	for _, s := range []string{m.Description, m.Message, m.ErrMsg} {
		if s != "" {
			return s
		}
	}
	return string(raw)
}

// decodeLinear16 converts little-endian PCM16 bytes to int16 samples, carrying
// over a trailing odd byte across WebSocket frame boundaries.
func decodeLinear16(carry, data []byte) ([]int16, []byte) {
	raw := data
	if len(carry) > 0 {
		raw = make([]byte, len(carry)+len(data))
		copy(raw, carry)
		copy(raw[len(carry):], data)
	}
	var nextCarry []byte
	if len(raw)%2 == 1 {
		nextCarry = []byte{raw[len(raw)-1]}
		raw = raw[:len(raw)-1]
	}
	if len(raw) == 0 {
		return nil, nextCarry
	}
	pcm := make([]int16, len(raw)/2)
	for i := range pcm {
		pcm[i] = int16(binary.LittleEndian.Uint16(raw[2*i:]))
	}
	return pcm, nextCarry
}
