// Package deepgram implements provider.StreamingASR over Deepgram's live
// WebSocket API (wss://api.deepgram.com/v1/listen): raw linear16 PCM in,
// interim and final Results out, and the Finalize control message used by the
// kernel at t_trigger so a final transcript is ready by commit.
package deepgram

import (
	"context"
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

// Default endpoint, KeepAlive, and stream liveness timeouts for Deepgram ASR.
const (
	DefaultURL               = "wss://api.deepgram.com/v1/listen"
	DefaultKeepAliveInterval = 5 * time.Second
	DefaultReadTimeout       = 15 * time.Second
	DefaultFinalizeTimeout   = 3 * time.Second
)

var (
	errASRReadTimeout     = errors.New("deepgram: read liveness timeout")
	errASRFinalizeTimeout = errors.New("deepgram: finalize response timeout")
)

// nova3MultiHintAllowed lists the 55 language codes accepted by Deepgram's
// Nova-3 multilingual language_hint parameter (passing an unsupported code
// causes HTTP 400 INVALID_QUERY_PARAMETER on WebSocket handshake).
var nova3MultiHintAllowed = map[string]bool{
	"af": true, "ar": true, "be": true, "bn": true, "bs": true, "bg": true,
	"ca": true, "zh": true, "zh-cn": true, "zh-hans": true, "zh-hk": true,
	"hr": true, "cs": true, "da": true, "nl": true, "nl-be": true,
	"en": true, "en-us": true, "en-gb": true, "en-au": true, "en-nz": true, "en-in": true, "en-ca": true,
	"et": true, "fi": true, "fr": true, "gl": true, "de": true, "el": true,
	"gu": true, "he": true, "hi": true, "hu": true, "id": true, "it": true,
	"ja": true, "kn": true, "ko": true, "lv": true, "lt": true, "mk": true,
	"ms": true, "mr": true, "no": true, "fa": true, "pl": true, "pt": true,
	"ro": true, "ru": true, "sr": true, "sk": true, "sl": true, "es": true,
	"sv": true, "tl": true, "ta": true, "te": true, "th": true, "tr": true,
	"uk": true, "vi": true, "xh": true, "zu": true,
}

func isValidNova3Hint(code string) bool {
	low := strings.ToLower(strings.TrimSpace(code))
	if low == "" {
		return false
	}
	if nova3MultiHintAllowed[low] {
		return true
	}
	if i := strings.IndexByte(low, '-'); i > 0 {
		return nova3MultiHintAllowed[low[:i]]
	}
	return false
}

// Config selects the model and endpoint. APIKey is required.
type Config struct {
	APIKey            string
	Model             string        // default "nova-3"
	Language          string        // default "en-US"; comma-separated list (e.g. "zh,en") maps to multi + language_hint
	URL               string        // default DefaultURL (override in tests)
	EndpointingMs     int           // optional Deepgram utterance endpointing in ms (default 150)
	KeepAliveInterval time.Duration // idle KeepAlive interval on /v1/listen (default 5s; <0 disables)
	ReadTimeout       time.Duration // max silence from server (incl. Pong) before closing (default 15s; <0 disables)
	FinalizeTimeout   time.Duration // max wait for any server frame after Finalize before closing (default 3s; <0 disables)
}

// ASR is one streaming recognition session (one per call).
type ASR struct {
	conn            *ws.Conn
	results         chan provider.ASRResult
	lastAudio       atomic.Int64 // unix nanos of last Push (or Dial)
	lastServerMsg   atomic.Int64 // unix nanos of last server frame or Pong (or Dial)
	finalizeTimeout time.Duration

	finalizeMu    sync.Mutex
	finalizeTimer *time.Timer

	mu     sync.Mutex
	err    error
	closed atomic.Bool
	done   chan struct{}
}

var _ provider.StreamingASR = (*ASR)(nil)

// applyLanguageQuery translates voxflow's language selector into Deepgram query
// parameters. Deepgram rejects comma-separated lists like "zh,en" in language=,
// so multi-language lists map to language=multi plus repeated language_hint on
// Nova-3 (filtered to Nova-3's supported hint allowlist to avoid HTTP 400).
func applyLanguageQuery(q url.Values, model, language string) {
	var parts []string
	for _, p := range strings.Split(language, ",") {
		if s := strings.TrimSpace(p); s != "" {
			parts = append(parts, s)
		}
	}
	if len(parts) == 0 {
		q.Set("language", "en-US")
		return
	}
	if len(parts) == 1 {
		q.Set("language", parts[0])
		return
	}
	q.Set("language", "multi")
	if strings.HasPrefix(strings.ToLower(model), "nova-3") {
		for _, hint := range parts {
			if isValidNova3Hint(hint) {
				q.Add("language_hint", hint)
			}
		}
	}
}

func supportsKeepAlive(rawURL, model string) bool {
	if strings.Contains(strings.ToLower(rawURL), "/v2/listen") {
		return false
	}
	if strings.HasPrefix(strings.ToLower(model), "flux") {
		return false
	}
	return true
}

// Dial opens the stream for 16 kHz mono PCM16 audio.
func Dial(ctx context.Context, cfg Config) (*ASR, error) {
	if cfg.APIKey == "" {
		return nil, errors.New("deepgram: APIKey is required")
	}
	if cfg.Model == "" {
		cfg.Model = DefaultASRModel
	}
	if cfg.URL == "" {
		cfg.URL = DefaultURL
	}
	q := url.Values{}
	q.Set("model", cfg.Model)
	applyLanguageQuery(q, cfg.Model, cfg.Language)
	q.Set("encoding", "linear16")
	q.Set("sample_rate", strconv.Itoa(clock.SampleRate))
	q.Set("channels", "1")
	q.Set("interim_results", "true")
	q.Set("smart_format", "true")
	epMs := cfg.EndpointingMs
	if epMs <= 0 {
		epMs = 150
	}
	q.Set("no_delay", "true")
	q.Set("endpointing", strconv.Itoa(epMs))
	h := http.Header{}
	h.Set("Authorization", "Token "+cfg.APIKey)
	conn, err := ws.Dial(ctx, cfg.URL+"?"+q.Encode(), h)
	if err != nil {
		return nil, fmt.Errorf("deepgram: %w", err)
	}
	readTimeout := cfg.ReadTimeout
	if readTimeout == 0 {
		readTimeout = DefaultReadTimeout
	}
	finalizeTimeout := cfg.FinalizeTimeout
	if finalizeTimeout == 0 {
		finalizeTimeout = DefaultFinalizeTimeout
	}
	a := &ASR{
		conn:            conn,
		results:         make(chan provider.ASRResult, 256),
		finalizeTimeout: finalizeTimeout,
		done:            make(chan struct{}),
	}
	nowNs := time.Now().UnixNano()
	a.lastAudio.Store(nowNs)
	a.lastServerMsg.Store(nowNs)
	conn.SetPongHandler(func() {
		a.lastServerMsg.Store(time.Now().UnixNano())
	})
	go a.readLoop()
	kaInterval := cfg.KeepAliveInterval
	if kaInterval == 0 {
		kaInterval = DefaultKeepAliveInterval
	}
	supportsKA := supportsKeepAlive(cfg.URL, cfg.Model)
	if (kaInterval > 0 && supportsKA) || readTimeout > 0 {
		go a.keepAliveLoop(kaInterval, supportsKA, readTimeout)
	}
	return a, nil
}

// Push sends raw PCM16 little-endian audio. ptsSamples is unused by the wire
// protocol (Deepgram times audio by position in the stream).
func (a *ASR) Push(pcm []byte, _ int64) error {
	a.lastAudio.Store(time.Now().UnixNano())
	return a.conn.WriteBinary(pcm)
}

func (a *ASR) keepAliveLoop(kaInterval time.Duration, supportsKA bool, readTimeout time.Duration) {
	pingInterval := readTimeout / 3
	if pingInterval <= 0 {
		pingInterval = kaInterval
	}
	tickInterval := kaInterval
	if tickInterval <= 0 || (pingInterval > 0 && pingInterval < tickInterval) {
		tickInterval = pingInterval
	}
	if tickInterval <= 0 {
		return
	}
	t := time.NewTicker(tickInterval)
	defer t.Stop()
	for {
		select {
		case <-a.done:
			return
		case now := <-t.C:
			if a.closed.Load() {
				return
			}
			if readTimeout > 0 {
				sinceServer := now.Sub(time.Unix(0, a.lastServerMsg.Load()))
				if sinceServer >= readTimeout {
					a.failStream(errASRReadTimeout)
					return
				}
				if sinceServer >= pingInterval {
					_ = a.conn.WritePing(nil)
				}
			}
			if kaInterval > 0 && supportsKA && now.Sub(time.Unix(0, a.lastAudio.Load())) >= kaInterval {
				_ = a.conn.WriteText(`{"type":"KeepAlive"}`)
			}
		}
	}
}

// Finalize asks Deepgram to flush buffered audio into a final result.
func (a *ASR) Finalize(context.Context) error {
	err := a.conn.WriteText(`{"type":"Finalize"}`)
	if err == nil && a.finalizeTimeout > 0 {
		a.armFinalizeTimer()
	}
	return err
}

func (a *ASR) armFinalizeTimer() {
	a.finalizeMu.Lock()
	defer a.finalizeMu.Unlock()
	if a.closed.Load() || a.finalizeTimer != nil {
		return
	}
	a.finalizeTimer = time.AfterFunc(a.finalizeTimeout, func() {
		a.failStream(errASRFinalizeTimeout)
	})
}

func (a *ASR) clearFinalizeTimer() {
	a.finalizeMu.Lock()
	if a.finalizeTimer != nil {
		a.finalizeTimer.Stop()
		a.finalizeTimer = nil
	}
	a.finalizeMu.Unlock()
}

func (a *ASR) setErr(err error) {
	a.mu.Lock()
	if a.err == nil {
		a.err = err
	}
	a.mu.Unlock()
}

// failStream terminates a stalled or errored stream so readLoop exits and
// upstream reconnect logic (switchableASR) can redial cleanly.
func (a *ASR) failStream(err error) {
	if a.closed.Load() {
		return
	}
	a.setErr(err)
	a.clearFinalizeTimer()
	_ = a.conn.Close()
}

// Results delivers partial and final transcripts; it is closed when the
// stream ends.
func (a *ASR) Results() <-chan provider.ASRResult { return a.results }

// Err reports why the stream ended (nil for a clean Close).
func (a *ASR) Err() error {
	a.mu.Lock()
	defer a.mu.Unlock()
	return a.err
}

// Close ends the stream politely and waits for the reader to stop.
func (a *ASR) Close() error {
	if a.closed.Swap(true) {
		<-a.done
		return nil
	}
	a.clearFinalizeTimer()
	_ = a.conn.WriteText(`{"type":"CloseStream"}`)
	err := a.conn.Close()
	<-a.done
	return err
}

type resultsMsg struct {
	Type     string  `json:"type"`
	Start    float64 `json:"start"`
	Duration float64 `json:"duration"`
	IsFinal  bool    `json:"is_final"`
	Channel  struct {
		DetectedLanguage string `json:"detected_language"`
		Alternatives     []struct {
			Transcript string   `json:"transcript"`
			Confidence float64  `json:"confidence"`
			Languages  []string `json:"languages"`
		} `json:"alternatives"`
	} `json:"channel"`
}

func parseResult(data []byte) (provider.ASRResult, bool) {
	var m resultsMsg
	if json.Unmarshal(data, &m) != nil || m.Type != "Results" || len(m.Channel.Alternatives) == 0 {
		return provider.ASRResult{}, false
	}
	alt := m.Channel.Alternatives[0]
	if alt.Transcript == "" {
		return provider.ASRResult{}, false
	}
	detectedLang := m.Channel.DetectedLanguage
	if detectedLang == "" && len(alt.Languages) > 0 {
		detectedLang = alt.Languages[0]
	}
	return provider.ASRResult{
		Text:         alt.Transcript,
		Final:        m.IsFinal,
		StartSamples: int64(m.Start * clock.SampleRate),
		EndSamples:   int64((m.Start + m.Duration) * clock.SampleRate),
		Confidence:   alt.Confidence,
		Language:     detectedLang,
	}, true
}

type asrErrorMsg struct {
	Type        string `json:"type"`
	Description string `json:"description"`
	Message     string `json:"message"`
	ErrMsg      string `json:"err_msg"`
}

func parseServerError(data []byte) (string, bool) {
	var m asrErrorMsg
	if json.Unmarshal(data, &m) != nil || !strings.EqualFold(m.Type, "Error") {
		return "", false
	}
	for _, s := range []string{m.Description, m.Message, m.ErrMsg} {
		if s != "" {
			return s, true
		}
	}
	return string(data), true
}

func (a *ASR) readLoop() {
	defer a.clearFinalizeTimer()
	defer close(a.done)
	defer close(a.results)
	for {
		op, data, err := a.conn.ReadMessage()
		if err != nil {
			var ce *ws.CloseError
			if !a.closed.Load() && (!errors.As(err, &ce) || ce.Code != ws.CloseNormal) {
				a.setErr(err)
			}
			return
		}
		a.lastServerMsg.Store(time.Now().UnixNano())
		if op != ws.OpText {
			continue
		}
		a.clearFinalizeTimer()
		if errDetail, isErr := parseServerError(data); isErr {
			a.setErr(fmt.Errorf("deepgram: %s", errDetail))
			_ = a.conn.Close()
			return
		}
		if res, ok := parseResult(data); ok {
			a.results <- res
		}
	}
}
