// Package cartesia implements provider.StreamingTTS over Cartesia's TTS
// WebSocket (wss://api.cartesia.ai/tts/websocket). One persistent connection
// per TTS value multiplexes generation contexts by context_id; text is pushed
// incrementally with `continue: true` so prosody carries across chunks, and
// audio comes back as base64 raw pcm_s16le at 16 kHz (the kernel rate, so no
// resampling is needed).
//
// Wire-format notes (from Cartesia's WebSocket reference, not verified against
// the live service while building this):
//   - auth: X-API-Key header. The API version is sent both as the
//     `cartesia_version` query parameter (what the reference lists) and as a
//     Cartesia-Version header; remove whichever the service rejects.
//   - voice is sent as a plain voice-id string.
//   - a context is closed by sending an empty transcript with continue=false.
package cartesia

import (
	"context"
	"crypto/rand"
	"encoding/base64"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"net/url"
	"sync"

	"github.com/sayhi-captain/voxflow/internal/clock"
	"github.com/sayhi-captain/voxflow/internal/lang"
	"github.com/sayhi-captain/voxflow/internal/provider"
	"github.com/sayhi-captain/voxflow/internal/ws"
)

// Default endpoint and API version for Cartesia streaming TTS.
const (
	DefaultURL     = "wss://api.cartesia.ai/tts/websocket"
	DefaultVersion = "2026-08-14" // example value on the reference page; override if rejected
)

// Config selects model, voice and endpoint. APIKey and VoiceID are required.
type Config struct {
	APIKey           string
	VoiceID          string
	Model            string // default "sonic-3.6"
	Version          string // default DefaultVersion
	URL              string // default DefaultURL (override in tests)
	MaxBufferDelayMs *int   // optional low-latency buffering cap in ms (nil omits; explicit 0 disables server buffering)
}

// TTS is a Cartesia streaming synthesizer. Safe for concurrent use.
type TTS struct {
	cfg Config

	mu          sync.Mutex
	conn        *ws.Conn
	gen         uint64 // connection generation, so a stale reader cannot clobber a new conn
	ctxs        map[string]*genCtx
	activeModel string
	dialM       sync.Mutex // serializes dialing
}

var _ provider.StreamingTTS = (*TTS)(nil)

// New validates cfg. It does not connect until the first Open.
func New(cfg Config) (*TTS, error) {
	if cfg.APIKey == "" {
		return nil, errors.New("cartesia: APIKey is required")
	}
	if cfg.VoiceID == "" {
		return nil, errors.New("cartesia: VoiceID is required (set CARTESIA_VOICE_ID)")
	}
	if cfg.Model == "" {
		cfg.Model = DefaultModel
	}
	if cfg.Version == "" {
		cfg.Version = DefaultVersion
	}
	if cfg.URL == "" {
		cfg.URL = DefaultURL
	}
	return &TTS{cfg: cfg, ctxs: make(map[string]*genCtx)}, nil
}

// ResolveModel selects the lowest-cost Cartesia model supporting reqLang,
// honoring cfg.Model when it already covers the requested language.
func (t *TTS) ResolveModel(reqLang string) string {
	if _, model, ok := provider.SelectModel(TTSModels, reqLang, t.cfg.Model); ok && model != "" {
		return model
	}
	return t.cfg.Model
}

// ActiveCap returns "cartesia/<model>" for the most recently resolved model.
func (t *TTS) ActiveCap() string {
	t.mu.Lock()
	m := t.activeModel
	t.mu.Unlock()
	if m == "" {
		m = t.cfg.Model
	}
	return "cartesia/" + m
}

type genCtx struct {
	id    string
	model string
	lang  string // ISO 639-1 language code for Cartesia (empty when omitted)
	t     *TTS
	sink  func(provider.TTSAudio)
	first bool
	ended bool   // done/error/cancelled: no more sink calls, no more pushes
	odd   []byte // trailing half-sample from the previous chunk (readLoop only)
}

type outputFormat struct {
	Container  string `json:"container"`
	Encoding   string `json:"encoding"`
	SampleRate int    `json:"sample_rate"`
}

type genRequest struct {
	ModelID          string       `json:"model_id"`
	Transcript       string       `json:"transcript"`
	Voice            string       `json:"voice"`
	Language         string       `json:"language,omitempty"`
	OutputFormat     outputFormat `json:"output_format"`
	ContextID        string       `json:"context_id"`
	Continue         bool         `json:"continue"`
	AddTimestamps    bool         `json:"add_timestamps,omitempty"`
	MaxBufferDelayMs *int         `json:"max_buffer_delay_ms,omitempty"`
}

// cartesiaLanguage maps a BCP-47 tag (e.g. "zh-CN", "en-US") to Cartesia's
// 2-letter ISO 639-1 code, returning "" for empty or "multi" so the field is omitted.
func cartesiaLanguage(l string) string { return lang.BaseTag(l) }

type cancelRequest struct {
	ContextID string `json:"context_id"`
	Cancel    bool   `json:"cancel"`
}

type wordTimestampsPayload struct {
	Words []string  `json:"words"`
	Start []float64 `json:"start"`
	End   []float64 `json:"end"`
}

type serverMsg struct {
	Type           string                 `json:"type"`
	ContextID      string                 `json:"context_id"`
	Data           string                 `json:"data"`
	Done           bool                   `json:"done"`
	StatusCode     int                    `json:"status_code"`
	Title          string                 `json:"title"`
	Message        string                 `json:"message"`
	WordTimestamps *wordTimestampsPayload `json:"word_timestamps,omitempty"`
}

func newContextID() string {
	var b [16]byte
	_, _ = rand.Read(b[:])
	b[6] = b[6]&0x0f | 0x40 // UUID v4 shape
	b[8] = b[8]&0x3f | 0x80
	h := hex.EncodeToString(b[:])
	return h[0:8] + "-" + h[8:12] + "-" + h[12:16] + "-" + h[16:20] + "-" + h[20:]
}

func (t *TTS) ensureConn(ctx context.Context) (*ws.Conn, uint64, error) {
	t.dialM.Lock()
	defer t.dialM.Unlock()
	t.mu.Lock()
	if t.conn != nil {
		c, g := t.conn, t.gen
		t.mu.Unlock()
		return c, g, nil
	}
	t.mu.Unlock()

	q := url.Values{}
	q.Set("cartesia_version", t.cfg.Version)
	h := http.Header{}
	h.Set("X-API-Key", t.cfg.APIKey)
	h.Set("Cartesia-Version", t.cfg.Version)
	conn, err := ws.Dial(ctx, t.cfg.URL+"?"+q.Encode(), h)
	if err != nil {
		return nil, 0, fmt.Errorf("cartesia: %w", err)
	}
	conn.MaxMessage = 4 << 20
	t.mu.Lock()
	t.gen++
	g := t.gen
	t.conn = conn
	t.mu.Unlock()
	go t.readLoop(conn, g)
	return conn, g, nil
}

// Warm opens the shared connection ahead of the first reply so the TLS and
// WebSocket handshake are not paid on the first turn of a call. It is safe to
// call repeatedly and concurrently; a later Open redials if the socket died.
func (t *TTS) Warm(ctx context.Context) error {
	_, _, err := t.ensureConn(ctx)
	return err
}

// Open starts a generation context. Text is supplied via the returned
// TTSInput; audio is delivered to sink until Final/Err or ctx is cancelled.
func (t *TTS) Open(ctx context.Context, req provider.TTSRequest, sink func(provider.TTSAudio)) (provider.TTSInput, error) {
	conn, _, err := t.ensureConn(ctx)
	if err != nil {
		return nil, err
	}
	model := t.ResolveModel(req.Language)
	g := &genCtx{id: newContextID(), model: model, lang: cartesiaLanguage(req.Language), t: t, sink: sink, first: true}
	t.mu.Lock()
	t.activeModel = model
	t.ctxs[g.id] = g
	t.mu.Unlock()

	go func() { // cancellation: tell Cartesia, then go quiet
		<-ctx.Done()
		t.mu.Lock()
		active := !g.ended
		g.ended = true
		delete(t.ctxs, g.id)
		t.mu.Unlock()
		if active {
			b, _ := json.Marshal(cancelRequest{ContextID: g.id, Cancel: true})
			_ = conn.WriteText(string(b))
		}
	}()
	return &input{g: g, conn: conn}, nil
}

type input struct {
	g    *genCtx
	conn *ws.Conn
}

// Push sends text for synthesis. Non-final chunks get a trailing space so
// words never fuse across chunk boundaries; last=true closes the context.
func (in *input) Push(text string, last bool) error {
	in.g.t.mu.Lock()
	ended := in.g.ended
	in.g.t.mu.Unlock()
	if ended {
		return errors.New("cartesia: context already ended")
	}
	if !last && text != "" {
		text += " "
	}
	b, err := json.Marshal(genRequest{
		ModelID: in.g.model, Transcript: text, Voice: in.g.t.cfg.VoiceID,
		Language:         in.g.lang,
		OutputFormat:     outputFormat{Container: "raw", Encoding: "pcm_s16le", SampleRate: clock.SampleRate},
		ContextID:        in.g.id,
		Continue:         !last,
		AddTimestamps:    true,
		MaxBufferDelayMs: in.g.t.cfg.MaxBufferDelayMs,
	})
	if err != nil {
		return err
	}
	return in.conn.WriteText(string(b))
}

func (t *TTS) readLoop(conn *ws.Conn, gen uint64) {
	var rerr error
	for {
		op, data, err := conn.ReadMessage()
		if err != nil {
			rerr = err
			break
		}
		if op != ws.OpText {
			continue
		}
		var m serverMsg
		if json.Unmarshal(data, &m) != nil {
			continue
		}
		t.mu.Lock()
		g := t.ctxs[m.ContextID]
		t.mu.Unlock()
		if g == nil {
			continue // cancelled or unknown context: drop late audio
		}
		switch m.Type {
		case "chunk":
			raw, err := base64.StdEncoding.DecodeString(m.Data)
			if err != nil || len(raw) == 0 {
				continue
			}
			// A chunk boundary can fall inside a 16-bit sample. Carry the odd
			// byte into the next chunk: dropping it would shift every later
			// sample by one byte and turn the rest of the reply into static.
			if len(g.odd) > 0 {
				raw = append(g.odd, raw...)
				g.odd = nil
			}
			if len(raw)%2 == 1 {
				g.odd = []byte{raw[len(raw)-1]}
				raw = raw[:len(raw)-1]
			}
			if len(raw) == 0 {
				continue
			}
			pcm := make([]int16, len(raw)/2)
			for i := range pcm {
				pcm[i] = int16(binary.LittleEndian.Uint16(raw[2*i:]))
			}
			a := provider.TTSAudio{First: g.first, PCM: pcm}
			g.first = false
			t.deliver(g, a, false)
		case "timestamps":
			if m.WordTimestamps != nil && len(m.WordTimestamps.Words) > 0 {
				n := len(m.WordTimestamps.Words)
				if len(m.WordTimestamps.Start) < n {
					n = len(m.WordTimestamps.Start)
				}
				if len(m.WordTimestamps.End) < n {
					n = len(m.WordTimestamps.End)
				}
				if n > 0 {
					ts := make([]provider.WordTimestamp, n)
					for i := 0; i < n; i++ {
						ts[i] = provider.WordTimestamp{
							Word:     m.WordTimestamps.Words[i],
							StartSec: m.WordTimestamps.Start[i],
							EndSec:   m.WordTimestamps.End[i],
						}
					}
					t.deliver(g, provider.TTSAudio{WordTimestamps: ts}, false)
				}
			}
		case "done":
			t.deliver(g, provider.TTSAudio{Final: true}, true)
		case "error":
			var err error
			if m.StatusCode > 0 {
				msg := m.Message
				if m.Title != "" && msg != "" {
					msg = m.Title + ": " + msg
				} else if m.Title != "" {
					msg = m.Title
				}
				err = &provider.HTTPStatusError{Provider: "cartesia", StatusCode: m.StatusCode, Message: msg}
			} else {
				err = fmt.Errorf("cartesia: %s: %s", m.Title, m.Message)
			}
			t.deliver(g, provider.TTSAudio{Final: true, Err: err}, true)
		}
	}
	// Connection lost: fail every live context and force a redial next time.
	t.mu.Lock()
	if t.gen == gen {
		t.conn = nil
	}
	var live []*genCtx
	for id, g := range t.ctxs {
		live = append(live, g)
		delete(t.ctxs, id)
	}
	t.mu.Unlock()
	for _, g := range live {
		t.deliver(g, provider.TTSAudio{Final: true, Err: fmt.Errorf("cartesia: connection lost: %w", rerr)}, true)
	}
}

// deliver calls the sink unless the context already ended; end=true retires it.
func (t *TTS) deliver(g *genCtx, a provider.TTSAudio, end bool) {
	t.mu.Lock()
	if g.ended {
		t.mu.Unlock()
		return
	}
	if end {
		g.ended = true
		delete(t.ctxs, g.id)
	}
	t.mu.Unlock()
	g.sink(a)
}

// Close closes the shared connection.
func (t *TTS) Close() error {
	t.mu.Lock()
	c := t.conn
	t.conn = nil
	t.mu.Unlock()
	if c != nil {
		return c.Close()
	}
	return nil
}
