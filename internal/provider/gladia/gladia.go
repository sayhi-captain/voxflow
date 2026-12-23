// Package gladia implements provider.StreamingASR over Gladia's Live V2
// streaming API (POST /v2/live session init + raw PCM16 binary WebSocket),
// supporting 100+ languages with real-time code-switching and per-utterance
// detected language tags.
package gladia

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/sayhi-captain/voxflow/internal/clock"
	"github.com/sayhi-captain/voxflow/internal/provider"
	"github.com/sayhi-captain/voxflow/internal/ws"
)

// Default endpoints and session parameters for Gladia Live V2 ASR.
const (
	DefaultURL            = "https://api.gladia.io/v2/live"
	USURL                 = "https://us.api.gladia.io/v2/live"
	EUURL                 = "https://eu.api.gladia.io/v2/live"
	DefaultModel          = "solaria-3"
	DefaultEndpointingSec = 0.25
)

var regionalFallbackURLs = []string{USURL, EUURL}

var defaultInitHTTPClient = func() *http.Client {
	if base, ok := http.DefaultTransport.(*http.Transport); ok && base != nil {
		tr := base.Clone()
		tr.MaxIdleConns = 32
		tr.MaxIdleConnsPerHost = 16
		tr.IdleConnTimeout = 90 * time.Second
		return &http.Client{Transport: tr, Timeout: 10 * time.Second}
	}
	return &http.Client{Timeout: 10 * time.Second}
}()

// Config selects the Gladia Live V2 model, language mode, and endpoint.
// APIKey is required.
type Config struct {
	APIKey         string
	Model          string       // default "solaria-1"
	Language       string       // "multi" / "" enables auto-detect + code-switching; BCP-47 locks a language
	URL            string       // default DefaultURL (override in tests)
	EndpointingSec float64      // default DefaultEndpointingSec (seconds of silence to finalize)
	Client         *http.Client // optional HTTP client for session init
}

// ASR is one Gladia Live V2 streaming recognition session (one per call).
type ASR struct {
	conn    *ws.Conn
	results chan provider.ASRResult

	mu     sync.Mutex
	err    error
	closed atomic.Bool
	done   chan struct{}
}

var _ provider.StreamingASR = (*ASR)(nil)

type languageConfig struct {
	Languages     []string `json:"languages"`
	CodeSwitching bool     `json:"code_switching"`
}

type messagesConfig struct {
	ReceivePartialTranscripts bool `json:"receive_partial_transcripts"`
	ReceiveFinalTranscripts   bool `json:"receive_final_transcripts"`
}

type initRequest struct {
	Encoding                          string         `json:"encoding"`
	BitDepth                          int            `json:"bit_depth"`
	SampleRate                        int            `json:"sample_rate"`
	Channels                          int            `json:"channels"`
	Model                             string         `json:"model,omitempty"`
	Endpointing                       float64        `json:"endpointing,omitempty"`
	MaximumDurationWithoutEndpointing float64        `json:"maximum_duration_without_endpointing,omitempty"`
	LanguageConfig                    languageConfig `json:"language_config"`
	MessagesConfig                    messagesConfig `json:"messages_config"`
}

type initResponse struct {
	ID  string `json:"id"`
	URL string `json:"url"`
}

// buildLanguageConfig maps a session language tag to Gladia's language_config.
// Empty or "multi" enables automatic multilingual code-switching across all
// supported languages; a comma-separated list (e.g. "zh,en") restricts
// code-switching to those candidate languages; a single BCP-47 tag (e.g. "zh-CN")
// locks recognition to that base ISO 639-1 language.
func buildLanguageConfig(lang string) languageConfig {
	lang = strings.TrimSpace(strings.ToLower(lang))
	if lang == "" || lang == "multi" {
		return languageConfig{
			Languages:     []string{},
			CodeSwitching: true,
		}
	}
	if strings.Contains(lang, ",") {
		parts := strings.Split(lang, ",")
		langs := make([]string, 0, len(parts))
		for _, p := range parts {
			p = strings.TrimSpace(p)
			if p == "" {
				continue
			}
			if i := strings.IndexByte(p, '-'); i > 0 {
				p = p[:i]
			}
			langs = append(langs, p)
		}
		if len(langs) > 0 {
			return languageConfig{
				Languages:     langs,
				CodeSwitching: len(langs) > 1,
			}
		}
	}
	if i := strings.IndexByte(lang, '-'); i > 0 {
		lang = lang[:i]
	}
	return languageConfig{
		Languages:     []string{lang},
		CodeSwitching: false,
	}
}

// ResolveModel selects the lowest-cost Gladia model supporting language.
// Empty / "multi" defaults to solaria-3 (cheapest, 42+ languages incl. zh/en
// with code-switching). For a comma-separated language list, solaria-3 is used
// when it covers every listed language; otherwise it falls back to solaria-1.
func ResolveModel(language, preferred string) string {
	pref := strings.TrimSpace(preferred)
	lang := strings.TrimSpace(strings.ToLower(language))
	if lang == "" || lang == "multi" {
		if pref != "" {
			return pref
		}
		return DefaultModel
	}
	if strings.Contains(lang, ",") {
		parts := strings.Split(lang, ",")
		sol3 := ASRModels[0]
		allCovered := true
		for _, p := range parts {
			p = strings.TrimSpace(p)
			if p == "" {
				continue
			}
			if !sol3.SupportsLanguage(p) {
				allCovered = false
				break
			}
		}
		if allCovered {
			if pref != "" {
				return pref
			}
			return DefaultModel
		}
		return "solaria-1"
	}
	if _, model, ok := provider.SelectModel(ASRModels, lang, pref); ok && model != "" {
		return model
	}
	if pref != "" {
		return pref
	}
	return DefaultModel
}

// Dial initializes a Gladia Live V2 session via HTTP POST and connects to the
// returned WebSocket URL for 16 kHz mono PCM16 streaming audio.
func Dial(ctx context.Context, cfg Config) (*ASR, error) {
	if strings.TrimSpace(cfg.APIKey) == "" {
		return nil, errors.New("gladia: APIKey is required")
	}
	cfg.Model = ResolveModel(cfg.Language, cfg.Model)
	if strings.TrimSpace(cfg.URL) == "" {
		cfg.URL = DefaultURL
	}
	if cfg.EndpointingSec <= 0 {
		cfg.EndpointingSec = DefaultEndpointingSec
	}
	httpClient := cfg.Client
	if httpClient == nil {
		httpClient = defaultInitHTTPClient
	}

	reqBody, err := json.Marshal(initRequest{
		Encoding:                          "wav/pcm",
		BitDepth:                          16,
		SampleRate:                        clock.SampleRate,
		Channels:                          1,
		Model:                             cfg.Model,
		Endpointing:                       cfg.EndpointingSec,
		MaximumDurationWithoutEndpointing: 5,
		LanguageConfig:                    buildLanguageConfig(cfg.Language),
		MessagesConfig: messagesConfig{
			ReceivePartialTranscripts: true,
			ReceiveFinalTranscripts:   true,
		},
	})
	if err != nil {
		return nil, fmt.Errorf("gladia: marshal init: %w", err)
	}

	initResp, err := initSession(ctx, httpClient, cfg.URL, cfg.APIKey, reqBody)
	if err != nil {
		return nil, err
	}

	conn, err := ws.Dial(ctx, initResp.URL, nil)
	if err != nil {
		return nil, fmt.Errorf("gladia: dial ws: %w", err)
	}
	a := &ASR{
		conn:    conn,
		results: make(chan provider.ASRResult, 256),
		done:    make(chan struct{}),
	}
	go a.readLoop()
	return a, nil
}

func initSession(ctx context.Context, httpClient *http.Client, endpoint, apiKey string, reqBody []byte) (initResponse, error) {
	urls := []string{endpoint}
	// Gladia Connect workspace keys are region-scoped (US/EU/Global). When using
	// the default global endpoint and receiving HTTP 401, automatically probe
	// regional endpoints so users do not have to configure GLADIA_URL manually.
	if endpoint == DefaultURL {
		urls = append(urls, regionalFallbackURLs...)
	}
	var lastErr error
	for i, u := range urls {
		resp, status, err := postInit(ctx, httpClient, u, apiKey, reqBody)
		if err == nil {
			return resp, nil
		}
		lastErr = err
		if status != http.StatusUnauthorized || i+1 >= len(urls) {
			break
		}
	}
	return initResponse{}, lastErr
}

func postInit(ctx context.Context, httpClient *http.Client, endpoint, apiKey string, reqBody []byte) (initResponse, int, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, endpoint, bytes.NewReader(reqBody))
	if err != nil {
		return initResponse{}, 0, fmt.Errorf("gladia: build init request: %w", err)
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("x-gladia-key", apiKey)

	resp, err := httpClient.Do(req)
	if err != nil {
		return initResponse{}, 0, fmt.Errorf("gladia: init session: %w", err)
	}
	defer func() { _ = resp.Body.Close() }()

	body, err := io.ReadAll(io.LimitReader(resp.Body, 16<<10))
	if err != nil {
		return initResponse{}, resp.StatusCode, fmt.Errorf("gladia: read init response: %w", err)
	}
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return initResponse{}, resp.StatusCode, fmt.Errorf("gladia: init session HTTP %d: %s", resp.StatusCode, strings.TrimSpace(string(body)))
	}

	var initResp initResponse
	if err := json.Unmarshal(body, &initResp); err != nil {
		return initResponse{}, resp.StatusCode, fmt.Errorf("gladia: decode init response: %w", err)
	}
	if strings.TrimSpace(initResp.URL) == "" {
		return initResponse{}, resp.StatusCode, errors.New("gladia: init response missing websocket url")
	}
	return initResp, resp.StatusCode, nil
}

// Push sends raw 16 kHz mono PCM16 little-endian audio as a WebSocket binary frame.
func (a *ASR) Push(pcm []byte, _ int64) error { return a.conn.WriteBinary(pcm) }

// Finalize sends Gladia Live V2's finalize control frame to flush the current
// utterance immediately without closing the session.
func (a *ASR) Finalize(context.Context) error {
	if a.closed.Load() {
		return nil
	}
	return a.conn.WriteText(`{"type":"finalize"}`)
}

// Results delivers partial and final transcripts; it is closed when the stream ends.
func (a *ASR) Results() <-chan provider.ASRResult { return a.results }

// Err reports why the stream ended (nil for a clean Close).
func (a *ASR) Err() error {
	a.mu.Lock()
	defer a.mu.Unlock()
	return a.err
}

// Close ends the Gladia session politely with stop_recording and waits for readLoop.
func (a *ASR) Close() error {
	if a.closed.Swap(true) {
		<-a.done
		return nil
	}
	_ = a.conn.WriteText(`{"type":"stop_recording"}`)
	err := a.conn.Close()
	<-a.done
	return err
}

type wsEvent struct {
	Type string `json:"type"`
	Data struct {
		IsFinal   bool `json:"is_final"`
		Utterance struct {
			Text       string  `json:"text"`
			Start      float64 `json:"start"`
			End        float64 `json:"end"`
			Language   string  `json:"language"`
			Confidence float64 `json:"confidence"`
		} `json:"utterance"`
	} `json:"data"`
}

func (a *ASR) readLoop() {
	defer close(a.done)
	defer close(a.results)
	for {
		op, data, err := a.conn.ReadMessage()
		if err != nil {
			var ce *ws.CloseError
			if !a.closed.Load() && (!errors.As(err, &ce) || ce.Code != ws.CloseNormal) {
				a.mu.Lock()
				a.err = err
				a.mu.Unlock()
			}
			return
		}
		if op != ws.OpText {
			continue
		}
		var ev wsEvent
		if json.Unmarshal(data, &ev) != nil || ev.Type != "transcript" {
			continue
		}
		text := strings.TrimSpace(ev.Data.Utterance.Text)
		if text == "" {
			continue
		}
		a.results <- provider.ASRResult{
			Text:         text,
			Final:        ev.Data.IsFinal,
			StartSamples: int64(ev.Data.Utterance.Start * clock.SampleRate),
			EndSamples:   int64(ev.Data.Utterance.End * clock.SampleRate),
			Confidence:   ev.Data.Utterance.Confidence,
			Language:     strings.TrimSpace(ev.Data.Utterance.Language),
		}
	}
}
