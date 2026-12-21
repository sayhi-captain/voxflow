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
type TTS struct {
	cfg TTSConfig
}

var _ provider.StreamingTTS = (*TTS)(nil)

// NewTTS validates cfg and applies defaults.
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
	return &TTS{cfg: cfg}, nil
}

// Close is a no-op (each generation opens and closes its own WebSocket).
func (t *TTS) Close() error { return nil }

func (t *TTS) dialURL() string {
	q := url.Values{}
	q.Set("model", t.cfg.Model)
	q.Set("encoding", "linear16")
	q.Set("sample_rate", strconv.Itoa(clock.SampleRate))
	return t.cfg.URL + "?" + q.Encode()
}

type ttsGen struct {
	conn *ws.Conn
	ctx  context.Context
	sink func(provider.TTSAudio)

	writeMu sync.Mutex
	hasText atomic.Bool
	flushed atomic.Bool
	closed  atomic.Bool
	done    chan struct{}
}

// Open dials a fresh /v1/speak WebSocket for one generation turn so barge-in
// cancellation tears down the stream immediately without cross-turn audio bleed.
func (t *TTS) Open(ctx context.Context, _ provider.TTSRequest, sink func(provider.TTSAudio)) (provider.TTSInput, error) {
	h := http.Header{}
	h.Set("Authorization", "Token "+t.cfg.APIKey)
	conn, err := ws.Dial(ctx, t.dialURL(), h)
	if err != nil {
		return nil, fmt.Errorf("deepgram tts: %w", err)
	}
	g := &ttsGen{
		conn: conn,
		ctx:  ctx,
		sink: sink,
		done: make(chan struct{}),
	}
	go g.readLoop()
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
	if trimmed != "" {
		payload, err := json.Marshal(struct {
			Type string `json:"type"`
			Text string `json:"text"`
		}{Type: "Speak", Text: trimmed})
		if err != nil {
			return err
		}
		if err := g.conn.WriteText(string(payload)); err != nil {
			return fmt.Errorf("deepgram tts: write speak: %w", err)
		}
		g.hasText.Store(true)
	}
	if last {
		if !g.hasText.Load() {
			// Nothing was sent to synthesize; finish cleanly without waiting for Flushed.
			g.closed.Store(true)
			_ = g.conn.WriteText(`{"type":"Close"}`)
			_ = g.conn.Close()
			if g.ctx.Err() == nil {
				g.sink(provider.TTSAudio{Final: true})
			}
			return nil
		}
		g.flushed.Store(true)
		if err := g.conn.WriteText(`{"type":"Flush"}`); err != nil {
			return fmt.Errorf("deepgram tts: write flush: %w", err)
		}
	}
	return nil
}

func (g *ttsGen) closeSocket() {
	if g.closed.Swap(true) {
		return
	}
	g.writeMu.Lock()
	_ = g.conn.WriteText(`{"type":"Close"}`)
	_ = g.conn.Close()
	g.writeMu.Unlock()
}

type speakServerMsg struct {
	Type        string `json:"type"`
	Description string `json:"description"`
	Message     string `json:"message"`
	ErrMsg      string `json:"err_msg"`
}

func (g *ttsGen) readLoop() {
	defer close(g.done)
	first := true
	var odd []byte
	for {
		op, data, err := g.conn.ReadMessage()
		if err != nil {
			g.handleReadErr(err)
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
				g.sink(provider.TTSAudio{First: first, PCM: pcm})
				first = false
			}
		case ws.OpText:
			if g.handleTextFrame(data) {
				return
			}
		}
	}
}

func (g *ttsGen) handleReadErr(err error) {
	if g.closed.Load() || g.ctx.Err() != nil {
		return
	}
	var ce *ws.CloseError
	if errors.As(err, &ce) && ce.Code == ws.CloseNormal && g.flushed.Load() {
		g.sink(provider.TTSAudio{Final: true})
		return
	}
	g.sink(provider.TTSAudio{Final: true, Err: fmt.Errorf("deepgram tts: %w", err)})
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
