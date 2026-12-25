package deepgram

import (
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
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

// DefaultFirstAudioTimeout bounds how long a Deepgram TTS connection may
// wait for the first PCM frame after sending text before retrying on a fresh
// WebSocket (or surfacing an error for fallback failover).
const DefaultFirstAudioTimeout = 2500 * time.Millisecond

var errFirstAudioTimeout = errors.New("first audio timeout")

// TTSConfig configures Deepgram WebSocket streaming TTS (/v1/speak for Aura-1/2
// and /v2/speak for Flux TTS). Only APIKey is required; Model defaults to the
// lowest-cost model supporting each turn's language (aura-asteria-en for English,
// flux-bo-zh for Chinese).
type TTSConfig struct {
	APIKey            string
	Model             string        // optional preferred model (e.g. "aura-asteria-en", "flux-bo-zh")
	Voice             string        // optional alias for Model when Model is empty or default
	URL               string        // optional endpoint override (used in tests or self-hosted endpoints)
	Speed             float64       // optional Flux TTS speed multiplier (0 = omit)
	Expressivity      int           // optional Flux TTS expressivity (-2..2; 0 = omit)
	FirstAudioTimeout time.Duration // optional first-audio watchdog (default 2.5s; <0 disables)
	Log               *slog.Logger  // optional logger for stale-pool retry / model selection warnings
}

// TTS synthesizes speech via Deepgram's streaming WebSocket API at 16 kHz raw
// linear16 PCM (matching the kernel rate with zero resampling overhead). It
// maintains per-model pre-warmed WebSocket pools so each turn skips TLS/WS
// handshake while dynamically routing each language to the cheapest capable model.
type TTS struct {
	cfg TTSConfig

	mu          sync.Mutex
	pools       map[string]*ws.Pool
	activeModel string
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
		cfg.URL = endpointForModel(model, DefaultTTSURL)
	}
	t := &TTS{
		cfg:         cfg,
		pools:       make(map[string]*ws.Pool),
		activeModel: model,
	}
	// Pre-register the default/configured model pool.
	t.poolFor(model, t.endpointFor(model))
	return t, nil
}

func isFluxModel(model string) bool {
	return strings.HasPrefix(strings.ToLower(strings.TrimSpace(model)), "flux-")
}

func endpointForModel(model, fallbackURL string) string {
	if mc, ok := provider.MatchModelByName(TTSModels, model); ok && mc.Endpoint != "" {
		return mc.Endpoint
	}
	if isFluxModel(model) {
		if strings.Contains(fallbackURL, "/v1/speak") {
			return strings.Replace(fallbackURL, "/v1/speak", "/v2/speak", 1)
		}
		return DefaultFluxTTSURL
	}
	if strings.TrimSpace(fallbackURL) != "" {
		return fallbackURL
	}
	return DefaultTTSURL
}

func (t *TTS) endpointFor(model string) string {
	// If the caller explicitly overrode URL to a non-default endpoint (e.g. a
	// test httptest server or self-hosted proxy), preserve that host/path.
	if u := strings.TrimSpace(t.cfg.URL); u != "" && u != DefaultTTSURL && u != DefaultFluxTTSURL {
		return u
	}
	return endpointForModel(model, t.cfg.URL)
}

// ResolveModel returns the cheapest Deepgram TTS model and endpoint capable of
// synthesizing reqLang, preserving the configured model when it supports reqLang.
func (t *TTS) ResolveModel(reqLang string) (model, endpoint string) {
	mc, resolved, ok := provider.SelectModel(TTSModels, reqLang, t.cfg.Model)
	if !ok {
		return t.cfg.Model, t.endpointFor(t.cfg.Model)
	}
	if strings.TrimSpace(t.cfg.URL) != "" && t.cfg.URL != DefaultTTSURL && t.cfg.URL != DefaultFluxTTSURL {
		return resolved, t.cfg.URL
	}
	if mc.Endpoint != "" {
		return resolved, mc.Endpoint
	}
	return resolved, t.endpointFor(resolved)
}

// ActiveCap reports the most recently selected Deepgram TTS capability string.
func (t *TTS) ActiveCap() string {
	t.mu.Lock()
	m := t.activeModel
	t.mu.Unlock()
	if m == "" {
		m = t.cfg.Model
	}
	return "deepgram/" + m
}

func (t *TTS) poolFor(model, endpoint string) *ws.Pool {
	key := endpoint + "|" + model
	t.mu.Lock()
	defer t.mu.Unlock()
	if p, ok := t.pools[key]; ok {
		return p
	}
	p := ws.NewPool(ws.PoolConfig{
		Dial: func(ctx context.Context) (*ws.Conn, error) {
			return t.dialConn(ctx, model, endpoint)
		},
		Size:       2,
		MaxIdleAge: 45 * time.Second,
	})
	t.pools[key] = p
	return p
}

func (t *TTS) dialConn(ctx context.Context, model, endpoint string) (*ws.Conn, error) {
	h := http.Header{}
	h.Set("Authorization", "Token "+t.cfg.APIKey)
	conn, err := ws.Dial(ctx, t.buildDialURL(model, endpoint), h)
	if err != nil {
		return nil, fmt.Errorf("deepgram tts: %w", err)
	}
	return conn, nil
}

// Warm pre-warms the default/configured Deepgram TTS WebSocket pool ahead of
// the first turn.
func (t *TTS) Warm(ctx context.Context) error {
	return t.WarmLanguages(ctx, nil)
}

type warmTarget struct {
	model    string
	endpoint string
}

// WarmLanguages pre-warms the configured default pool plus any distinct
// model/endpoint pools required for the requested concrete languages (e.g.
// ["zh", "en"] warms both aura-asteria-en and flux-bo-zh in parallel).
// Secondary language pool failures are logged without failing the primary warm.
func (t *TTS) WarmLanguages(ctx context.Context, langs []string) error {
	targets := t.resolveWarmTargets(langs)
	if len(targets) == 1 {
		return t.poolFor(targets[0].model, targets[0].endpoint).Warm(ctx)
	}
	errs := make([]error, len(targets))
	var wg sync.WaitGroup
	for i, tgt := range targets {
		wg.Add(1)
		go func(idx int, wt warmTarget) {
			defer wg.Done()
			errs[idx] = t.poolFor(wt.model, wt.endpoint).Warm(ctx)
		}(i, tgt)
	}
	wg.Wait()
	for i := 1; i < len(targets); i++ {
		if errs[i] != nil && t.cfg.Log != nil && ctx.Err() == nil {
			t.cfg.Log.LogAttrs(ctx, slog.LevelWarn, "tts_lang_warmup_failed",
				slog.String("provider", "deepgram"),
				slog.String("model", targets[i].model),
				slog.String("endpoint", targets[i].endpoint),
				slog.String("err", errs[i].Error()),
			)
		}
	}
	return errs[0]
}

func (t *TTS) resolveWarmTargets(langs []string) []warmTarget {
	defModel := t.cfg.Model
	defEndpoint := t.endpointFor(defModel)
	targets := []warmTarget{{model: defModel, endpoint: defEndpoint}}
	seen := map[string]struct{}{defEndpoint + "|" + defModel: {}}
	for _, raw := range langs {
		l := strings.ToLower(strings.TrimSpace(raw))
		if l == "" || l == "multi" || l == "auto" {
			continue
		}
		m, ep := t.ResolveModel(l)
		key := ep + "|" + m
		if _, ok := seen[key]; ok {
			continue
		}
		seen[key] = struct{}{}
		targets = append(targets, warmTarget{model: m, endpoint: ep})
	}
	return targets
}

// Close shuts down all WebSocket pools and closes any idle connections.
func (t *TTS) Close() error {
	t.mu.Lock()
	pools := make([]*ws.Pool, 0, len(t.pools))
	for _, p := range t.pools {
		pools = append(pools, p)
	}
	t.pools = make(map[string]*ws.Pool)
	t.mu.Unlock()
	var errs []error
	for _, p := range pools {
		if err := p.Close(); err != nil {
			errs = append(errs, err)
		}
	}
	return errors.Join(errs...)
}

func (t *TTS) dialURL() string {
	return t.buildDialURL(t.cfg.Model, t.endpointFor(t.cfg.Model))
}

func (t *TTS) buildDialURL(model, endpoint string) string {
	q := url.Values{}
	q.Set("model", model)
	q.Set("encoding", "linear16")
	q.Set("sample_rate", strconv.Itoa(clock.SampleRate))
	if isFluxModel(model) {
		if t.cfg.Speed > 0 {
			q.Set("speed", strconv.FormatFloat(t.cfg.Speed, 'f', -1, 64))
		}
		if t.cfg.Expressivity != 0 {
			q.Set("expressivity", strconv.Itoa(t.cfg.Expressivity))
		}
	}
	return endpoint + "?" + q.Encode()
}

type speakChunk struct {
	text string
	last bool
}

type ttsGen struct {
	t        *TTS
	model    string
	endpoint string
	isFlux   bool
	conn     *ws.Conn
	ctx      context.Context
	sink     func(provider.TTSAudio)

	writeMu         sync.Mutex
	pending         []speakChunk
	audioSeen       bool
	retried         bool
	firstFlushed    bool
	firstAudioTimer *time.Timer
	flushMu         sync.Mutex // guards pendingFlushes and finalFlushed atomically
	pendingFlushes  int
	finalFlushed    bool
	hasText         atomic.Bool
	flushed         atomic.Bool
	closed          atomic.Bool
	done            chan struct{}
	doneOnce        sync.Once
}

func (g *ttsGen) finishDone() {
	g.doneOnce.Do(func() { close(g.done) })
}

// Open acquires a pre-warmed WebSocket for the cheapest model supporting
// req.Language (/v1/speak for Aura-1/2, /v2/speak for Flux TTS).
func (t *TTS) Open(ctx context.Context, req provider.TTSRequest, sink func(provider.TTSAudio)) (provider.TTSInput, error) {
	model, endpoint := t.ResolveModel(req.Language)
	t.mu.Lock()
	prev := t.activeModel
	t.activeModel = model
	t.mu.Unlock()
	if t.cfg.Log != nil && prev != "" && prev != model {
		t.cfg.Log.LogAttrs(ctx, slog.LevelInfo, "deepgram_tts_model_switched",
			slog.String("from", prev),
			slog.String("to", model),
			slog.String("language", req.Language),
			slog.String("endpoint", endpoint),
		)
	}
	conn, err := t.poolFor(model, endpoint).Acquire(ctx)
	if err != nil {
		return nil, err
	}
	g := &ttsGen{
		t:        t,
		model:    model,
		endpoint: endpoint,
		isFlux:   isFluxModel(model),
		conn:     conn,
		ctx:      ctx,
		sink:     sink,
		done:     make(chan struct{}),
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
// {"type":"Flush"} when last is true. On legacy /v1/speak (Aura), it also
// flushes the first non-empty chunk immediately so short opening sentences do
// not wait for subsequent LLM chunks before starting synthesis. Flux (/v2/speak)
// auto-flushes at clause boundaries and treats Flush as end-of-turn, so it is
// only flushed when last is true.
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
			if rerr := g.retryFreshLocked(err); rerr == nil {
				return nil
			}
		}
		return err
	}
	return nil
}

func (g *ttsGen) writeChunkLocked(conn *ws.Conn, trimmed string, last bool) error {
	if trimmed != "" {
		speakText := trimmed
		// Deepgram concatenates successive Speak frames verbatim without adding
		// whitespace. Append a single trailing space on non-final ASCII-ending
		// chunks so consecutive Latin/English sentences never fuse (e.g.
		// "Hello world.How are you?"), while keeping CJK chunks space-free.
		if !last && speakText[len(speakText)-1] < 0x80 {
			speakText += " "
		}
		payload, err := json.Marshal(struct {
			Type string `json:"type"`
			Text string `json:"text"`
		}{Type: "Speak", Text: speakText})
		if err != nil {
			return err
		}
		if err := conn.WriteText(string(payload)); err != nil {
			return fmt.Errorf("deepgram tts: write speak: %w", err)
		}
		g.hasText.Store(true)
		g.armFirstAudioTimerLocked(conn)
		if !last && !g.isFlux && !g.firstFlushed {
			g.firstFlushed = true
			if err := g.sendFlushLocked(conn, false); err != nil {
				return fmt.Errorf("deepgram tts: write early flush: %w", err)
			}
		}
	}
	if last {
		if !g.hasText.Load() {
			g.closed.Store(true)
			_ = conn.WriteText(`{"type":"Close"}`)
			_ = conn.Close()
			if g.ctx.Err() == nil {
				g.sink(provider.TTSAudio{Final: true})
			}
			return nil
		}
		if err := g.sendFlushLocked(conn, true); err != nil {
			return fmt.Errorf("deepgram tts: write flush: %w", err)
		}
	}
	return nil
}

// sendFlushLocked records an in-flight Flush before writing so handleTextFrame
// never confuses an early-flush Flushed ack with the end-of-turn Flushed ack.
func (g *ttsGen) sendFlushLocked(conn *ws.Conn, final bool) error {
	g.flushMu.Lock()
	g.pendingFlushes++
	if final {
		g.finalFlushed = true
	}
	g.flushMu.Unlock()
	if final {
		g.flushed.Store(true)
	}
	if err := conn.WriteText(`{"type":"Flush"}`); err != nil {
		g.flushMu.Lock()
		if g.pendingFlushes > 0 {
			g.pendingFlushes--
		}
		if final {
			g.finalFlushed = false
		}
		g.flushMu.Unlock()
		if final {
			g.flushed.Store(false)
		}
		return err
	}
	return nil
}

func (g *ttsGen) onFlushedAck() bool {
	g.flushMu.Lock()
	defer g.flushMu.Unlock()
	if g.pendingFlushes > 0 {
		g.pendingFlushes--
	}
	return g.finalFlushed && g.pendingFlushes == 0
}

// retryFreshLocked discards a stale pooled connection that failed before any
// audio was received, dials a fresh WebSocket, replays buffered chunks, and
// starts a new reader goroutine. Caller must hold g.writeMu.
func (g *ttsGen) retryFreshLocked(cause error) error {
	if g.retried || g.audioSeen || g.closed.Load() || g.ctx.Err() != nil {
		return errors.New("deepgram tts: retry unavailable")
	}
	g.retried = true
	g.stopFirstAudioTimerLocked()
	if g.t.cfg.Log != nil {
		g.t.cfg.Log.LogAttrs(g.ctx, slog.LevelWarn, "tts_pool_retry",
			slog.String("provider", "deepgram"),
			slog.String("model", g.model),
			slog.String("err", cause.Error()),
		)
	}
	old := g.conn
	if old != nil {
		_ = old.Close()
	}
	fresh, err := g.t.dialConn(g.ctx, g.model, g.endpoint)
	if err != nil {
		return err
	}
	g.conn = fresh
	g.hasText.Store(false)
	g.flushed.Store(false)
	g.firstFlushed = false
	g.flushMu.Lock()
	g.pendingFlushes = 0
	g.finalFlushed = false
	g.flushMu.Unlock()
	for _, ch := range g.pending {
		if err := g.writeChunkLocked(fresh, ch.text, ch.last); err != nil {
			g.stopFirstAudioTimerLocked()
			_ = fresh.Close()
			return err
		}
	}
	go g.readLoop(fresh)
	return nil
}

func (g *ttsGen) firstAudioTimeout() time.Duration {
	d := g.t.cfg.FirstAudioTimeout
	if d == 0 {
		return DefaultFirstAudioTimeout
	}
	if d < 0 {
		return 0
	}
	return d
}

func (g *ttsGen) armFirstAudioTimerLocked(conn *ws.Conn) {
	if g.audioSeen || g.closed.Load() || g.firstAudioTimer != nil {
		return
	}
	d := g.firstAudioTimeout()
	if d <= 0 {
		return
	}
	g.firstAudioTimer = time.AfterFunc(d, func() {
		g.onFirstAudioTimeout(conn)
	})
}

func (g *ttsGen) stopFirstAudioTimerLocked() {
	if g.firstAudioTimer != nil {
		g.firstAudioTimer.Stop()
		g.firstAudioTimer = nil
	}
}

func (g *ttsGen) onFirstAudioTimeout(conn *ws.Conn) {
	if g.closed.Load() || g.ctx.Err() != nil {
		return
	}
	g.writeMu.Lock()
	if g.conn != conn || g.audioSeen || g.closed.Load() || g.ctx.Err() != nil {
		g.writeMu.Unlock()
		return
	}
	g.firstAudioTimer = nil
	if !g.retried {
		rerr := g.retryFreshLocked(errFirstAudioTimeout)
		g.writeMu.Unlock()
		if rerr == nil {
			return
		}
		g.closeSocket()
		g.sink(provider.TTSAudio{Final: true, Err: fmt.Errorf("deepgram tts: %w", rerr)})
		g.finishDone()
		return
	}
	g.writeMu.Unlock()
	g.closeSocket()
	g.sink(provider.TTSAudio{Final: true, Err: fmt.Errorf("deepgram tts: %w", errFirstAudioTimeout)})
	g.finishDone()
}

func (g *ttsGen) closeSocket() {
	if g.closed.Swap(true) {
		return
	}
	g.writeMu.Lock()
	g.stopFirstAudioTimerLocked()
	if g.conn != nil {
		_ = g.conn.WriteText(`{"type":"Close"}`)
		_ = g.conn.Close()
	}
	g.writeMu.Unlock()
}

type speakServerMsg struct {
	Type        string `json:"type"`
	Code        string `json:"code"`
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
					g.stopFirstAudioTimerLocked()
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
		g.writeMu.Unlock()
		return false
	}
	audioSeen := g.audioSeen
	var ce *ws.CloseError
	if errors.As(err, &ce) && ce.Code == ws.CloseNormal && g.flushed.Load() && (audioSeen || !g.hasText.Load()) {
		g.stopFirstAudioTimerLocked()
		g.writeMu.Unlock()
		g.sink(provider.TTSAudio{Final: true})
		return true
	}
	if !audioSeen && !g.retried {
		rerr := g.retryFreshLocked(err)
		g.writeMu.Unlock()
		if rerr == nil {
			return false
		}
	} else {
		g.stopFirstAudioTimerLocked()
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
		// On Flux (/v2/speak), Flushed only acknowledges Flush before audio
		// finishes streaming; SpeechMetadata is the sole end-of-turn signal.
		if g.isFlux {
			return false
		}
		if !g.onFlushedAck() {
			return false
		}
		g.closeSocket()
		if g.ctx.Err() == nil {
			g.sink(provider.TTSAudio{Final: true})
		}
		return true
	case "SpeechMetadata":
		if !g.flushed.Load() {
			return false
		}
		g.closeSocket()
		if g.ctx.Err() == nil {
			g.sink(provider.TTSAudio{Final: true})
		}
		return true
	case "Warning":
		if g.t.cfg.Log != nil {
			g.t.cfg.Log.LogAttrs(g.ctx, slog.LevelWarn, "deepgram_tts_warning",
				slog.String("model", g.model),
				slog.String("code", m.Code),
				slog.String("detail", speakErrorDetail(m, data)),
			)
		}
		return false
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
