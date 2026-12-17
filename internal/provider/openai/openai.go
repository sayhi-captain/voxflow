// Package openai implements provider.LLM over the Chat Completions streaming
// API (POST {base}/chat/completions with stream=true, server-sent events).
package openai

import (
	"bufio"
	"bytes"
	"compress/gzip"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"net/http/httptrace"
	"strings"
	"sync"
	"time"

	"github.com/sayhi-captain/voxflow/internal/provider"
	"github.com/sayhi-captain/voxflow/internal/state"
)

const DefaultBaseURL = "https://api.openai.com/v1"

// Secret is a sensitive credential string that always redacts itself when logged
// through log/slog.
type Secret string

// LogValue implements slog.LogValuer so secrets are never leaked in structured logs.
func (Secret) LogValue() slog.Value { return slog.StringValue("[redacted]") }

// Config selects the endpoint and model. APIKey and Model are required; the
// model is deliberately not defaulted because model names are retired over time.
type Config struct {
	APIKey  string
	Model   string
	BaseURL string       // default DefaultBaseURL
	Client  *http.Client // default http.DefaultClient (honours HTTPS_PROXY)
	// Provider optionally names the upstream vendor (e.g. "deepseek", "dashscope",
	// "groq", "openrouter", "openai", "vllm") for thinking-parameter dialect selection.
	// When empty, the dialect is inferred from BaseURL.
	Provider string
	// ExtraBody optionally overrides the default dialect thinking parameters.
	ExtraBody map[string]any
	// OnTiming, if set, is called once per request (from the reader goroutine)
	// with a latency breakdown, so slow first tokens can be attributed to
	// connection setup, server queueing, reasoning, or generation.
	OnTiming func(Timing)
	// AllowCompression lets the client negotiate gzip. Off by default: a
	// compressed SSE stream can be held back by a proxy/CDN until a buffer
	// fills, delaying the first token behind the response headers.
	AllowCompression bool
	// EnableThinking leaves reasoning/thinking enabled when true. By default
	// (false) ThinkingController injects provider-appropriate parameters to
	// disable hidden reasoning tokens before the first spoken word.
	EnableThinking bool
}

// LogValue implements slog.LogValuer so logging Config never leaks APIKey.
func (c Config) LogValue() slog.Value {
	return slog.GroupValue(
		slog.Any("api_key", Secret(c.APIKey)),
		slog.String("model", c.Model),
		slog.String("base_url", c.BaseURL),
		slog.String("provider", c.Provider),
		slog.Bool("enable_thinking", c.EnableThinking),
		slog.Bool("allow_compression", c.AllowCompression),
	)
}

// Timing is the latency breakdown of one streamed request. All durations are
// measured using Go's monotonic clock from the moment the request was handed
// to the HTTP client.
type Timing struct {
	Tags          state.Tags
	Dialect       Dialect
	Model         string
	ThinkingParam string
	ReusedConn    bool          // an idle keep-alive connection was reused
	Connect       time.Duration // DNS + TCP + TLS (0 when reused)
	Headers       time.Duration // until the response status line arrived
	FirstToken    time.Duration // until the first non-empty content delta
	ReasoningSeen bool          // upstream emitted delta.reasoning_content
	ReasoningTime time.Duration // elapsed from first reasoning delta to first content delta (or cancel/end)
	Total         time.Duration // until the stream ended
	Status        int
	CompletedOK   bool
	CancelStage   string // "llm_headers", "llm_reasoning", or "llm_stream" when cancelled
	Err           error
}

// LLM streams replies.
type LLM struct {
	cfg      Config
	thinking *ThinkingController
}

var _ provider.LLM = (*LLM)(nil)

// New validates cfg and returns an LLM.
func New(cfg Config) (*LLM, error) {
	if cfg.APIKey == "" {
		return nil, errors.New("openai: APIKey is required")
	}
	if cfg.Model == "" {
		return nil, errors.New("openai: Model is required (set OPENAI_MODEL)")
	}
	if cfg.BaseURL == "" {
		cfg.BaseURL = DefaultBaseURL
	}
	if cfg.Client == nil {
		cfg.Client = http.DefaultClient
	}
	tc := NewThinkingController(
		WithProvider(cfg.Provider),
		WithBaseURL(cfg.BaseURL),
		WithExtraBody(cfg.ExtraBody),
	)
	return &LLM{cfg: cfg, thinking: tc}, nil
}

// Dialect returns the resolved upstream protocol dialect.
func (l *LLM) Dialect() Dialect { return l.thinking.Dialect() }

type chatMessage struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}

type chatChunk struct {
	Choices []struct {
		Delta struct {
			Content          string `json:"content"`
			ReasoningContent string `json:"reasoning_content"`
		} `json:"delta"`
		FinishReason *string `json:"finish_reason"`
	} `json:"choices"`
	Error *struct {
		Message string `json:"message"`
	} `json:"error"`
}

// Generate starts streaming and returns immediately; sink is called from a
// reader goroutine with text deltas, then a Final chunk (or an Err chunk).
// Cancelling ctx aborts the request and silences the sink.
func (l *LLM) Generate(ctx context.Context, req provider.LLMRequest, sink func(provider.LLMChunk)) error {
	msgs := make([]chatMessage, 0, len(req.History)+2)
	if req.System != "" {
		msgs = append(msgs, chatMessage{Role: "system", Content: req.System})
	}
	for _, m := range req.History {
		msgs = append(msgs, chatMessage{Role: m.Role, Content: m.Content})
	}
	if len(req.History) == 0 && req.UserText != "" {
		msgs = append(msgs, chatMessage{Role: "user", Content: req.UserText})
	}

	endpoint := strings.TrimRight(l.cfg.BaseURL, "/") + "/chat/completions"
	cacheKey := l.cfg.BaseURL + "|" + l.cfg.Model

	go func() {
		l.stream(ctx, req.Tags, endpoint, cacheKey, msgs, sink)
	}()
	return nil
}

func (l *LLM) buildRequest(ctx context.Context, endpoint, cacheKey string, msgs []chatMessage) (*http.Request, string, error) {
	payload := map[string]any{
		"model":    l.cfg.Model,
		"messages": msgs,
		"stream":   true,
	}
	thinkingParam := "enabled"
	if !l.cfg.EnableThinking {
		thinkingParam = l.thinking.Apply(cacheKey, payload)
	}
	body, err := json.Marshal(payload)
	if err != nil {
		return nil, thinkingParam, err
	}
	hr, err := http.NewRequestWithContext(ctx, http.MethodPost, endpoint, bytes.NewReader(body))
	if err != nil {
		return nil, thinkingParam, err
	}
	hr.Header.Set("Authorization", "Bearer "+l.cfg.APIKey)
	hr.Header.Set("Content-Type", "application/json")
	hr.Header.Set("Accept", "text/event-stream")
	if !l.cfg.AllowCompression {
		hr.Header.Set("Accept-Encoding", "identity")
	}
	return hr, thinkingParam, nil
}

func (l *LLM) stream(ctx context.Context, tags state.Tags, endpoint, cacheKey string, msgs []chatMessage, sink func(provider.LLMChunk)) {
	emit := func(c provider.LLMChunk) {
		if ctx.Err() == nil {
			sink(c)
		}
	}

	tm := Timing{
		Tags:    tags,
		Dialect: l.thinking.Dialect(),
		Model:   l.cfg.Model,
	}
	t0 := time.Now()
	var (
		mu             sync.Mutex
		connStart      time.Time
		reasoningStart time.Time
		stage          = "llm_headers"
	)

	if l.cfg.OnTiming != nil {
		defer func() {
			mu.Lock()
			if tm.ReasoningSeen && tm.ReasoningTime == 0 && !reasoningStart.IsZero() {
				tm.ReasoningTime = time.Since(reasoningStart)
			}
			if ctx.Err() != nil && !tm.CompletedOK {
				tm.CancelStage = stage
				if tm.Err == nil {
					tm.Err = ctx.Err()
				}
			}
			tm.Total = time.Since(t0)
			out := tm
			mu.Unlock()
			l.cfg.OnTiming(out)
		}()
	}

	var resp *http.Response
	const maxAttempts = 3
	for attempt := 0; attempt < maxAttempts; attempt++ {
		hr, thinkingParam, err := l.buildRequest(ctx, endpoint, cacheKey, msgs)
		if err != nil {
			mu.Lock()
			tm.ThinkingParam = thinkingParam
			tm.Err = err
			mu.Unlock()
			emit(provider.LLMChunk{Err: fmt.Errorf("openai: %w", err)})
			return
		}
		mu.Lock()
		tm.ThinkingParam = thinkingParam
		mu.Unlock()

		if l.cfg.OnTiming != nil {
			trace := &httptrace.ClientTrace{
				GetConn: func(string) {
					mu.Lock()
					connStart = time.Now()
					mu.Unlock()
				},
				GotConn: func(i httptrace.GotConnInfo) {
					mu.Lock()
					defer mu.Unlock()
					tm.ReusedConn = i.Reused
					if !i.Reused {
						tm.Connect = time.Since(connStart)
					}
				},
			}
			hr = hr.WithContext(httptrace.WithClientTrace(hr.Context(), trace))
		}

		r, err := l.cfg.Client.Do(hr)
		if err != nil {
			mu.Lock()
			tm.Err = err
			mu.Unlock()
			emit(provider.LLMChunk{Err: fmt.Errorf("openai: %w", err)})
			return
		}
		mu.Lock()
		tm.Headers = time.Since(t0)
		tm.Status = r.StatusCode
		mu.Unlock()

		if r.StatusCode == http.StatusOK {
			resp = r
			break
		}

		b, _ := io.ReadAll(io.LimitReader(r.Body, 4096))
		_ = r.Body.Close()
		errBody := strings.TrimSpace(string(b))

		if r.StatusCode == http.StatusBadRequest && !l.cfg.EnableThinking && attempt+1 < maxAttempts {
			if _, shouldRetry := l.thinking.RecordBadRequest(cacheKey, errBody); shouldRetry {
				continue
			}
		}

		reqErr := fmt.Errorf("openai: %s: %s", r.Status, errBody)
		mu.Lock()
		tm.Err = reqErr
		mu.Unlock()
		emit(provider.LLMChunk{Err: reqErr})
		return
	}

	if resp == nil {
		return
	}
	defer resp.Body.Close()

	mu.Lock()
	stage = "llm_stream"
	mu.Unlock()

	var body io.Reader = resp.Body
	if resp.Header.Get("Content-Encoding") == "gzip" && !resp.Uncompressed {
		// We asked for identity, but a server may compress anyway; Go only
		// decodes transparently when it set the header itself.
		zr, err := gzip.NewReader(resp.Body)
		if err != nil {
			mu.Lock()
			tm.Err = err
			mu.Unlock()
			emit(provider.LLMChunk{Err: fmt.Errorf("openai: gzip: %w", err)})
			return
		}
		defer zr.Close()
		body = zr
	}

	sc := bufio.NewScanner(body)
	sc.Buffer(make([]byte, 64*1024), 1<<20)
	finished := false
	for sc.Scan() {
		line := sc.Text()
		if !strings.HasPrefix(line, "data:") {
			continue // blank separators, comments, event: lines
		}
		payload := strings.TrimSpace(strings.TrimPrefix(line, "data:"))
		if payload == "[DONE]" {
			mu.Lock()
			tm.CompletedOK = true
			reasoningDur := tm.ReasoningTime
			mu.Unlock()
			emit(provider.LLMChunk{Final: true, ReasoningDur: reasoningDur})
			return
		}
		var ck chatChunk
		if json.Unmarshal([]byte(payload), &ck) != nil {
			continue
		}
		if ck.Error != nil {
			streamErr := fmt.Errorf("openai: %s", ck.Error.Message)
			mu.Lock()
			tm.Err = streamErr
			mu.Unlock()
			emit(provider.LLMChunk{Err: streamErr})
			return
		}
		for _, ch := range ck.Choices {
			if ch.Delta.ReasoningContent != "" {
				firstReasoning := false
				mu.Lock()
				if !tm.ReasoningSeen {
					tm.ReasoningSeen = true
					reasoningStart = time.Now()
					stage = "llm_reasoning"
					firstReasoning = true
				}
				mu.Unlock()
				if firstReasoning {
					emit(provider.LLMChunk{Reasoning: true})
				}
			}
			if ch.Delta.Content != "" {
				var reasoningDur time.Duration
				mu.Lock()
				if tm.FirstToken == 0 {
					tm.FirstToken = time.Since(t0)
					stage = "llm_stream"
					if tm.ReasoningSeen && tm.ReasoningTime == 0 && !reasoningStart.IsZero() {
						tm.ReasoningTime = time.Since(reasoningStart)
					}
					reasoningDur = tm.ReasoningTime
				}
				mu.Unlock()
				emit(provider.LLMChunk{Text: ch.Delta.Content, ReasoningDur: reasoningDur})
			}
			if ch.FinishReason != nil {
				finished = true
			}
		}
	}

	switch {
	case ctx.Err() != nil:
		mu.Lock()
		tm.Err = ctx.Err()
		mu.Unlock()
	case finished:
		mu.Lock()
		tm.CompletedOK = true
		reasoningDur := tm.ReasoningTime
		mu.Unlock()
		emit(provider.LLMChunk{Final: true, ReasoningDur: reasoningDur})
	default:
		err := sc.Err()
		if err == nil {
			err = io.ErrUnexpectedEOF
		}
		streamErr := fmt.Errorf("openai: stream ended early: %w", err)
		mu.Lock()
		tm.Err = streamErr
		mu.Unlock()
		emit(provider.LLMChunk{Err: streamErr})
	}
}

// Warm establishes (and leaves idle in the client's pool) a connection to the
// API host so the first real request skips DNS/TCP/TLS. It issues a cheap
// authenticated GET of {BaseURL}/models and ignores the response status;
// providers that lack that route still complete the handshake.
func (l *LLM) Warm(ctx context.Context) error {
	r, err := http.NewRequestWithContext(ctx, http.MethodGet, strings.TrimRight(l.cfg.BaseURL, "/")+"/models", nil)
	if err != nil {
		return err
	}
	r.Header.Set("Authorization", "Bearer "+l.cfg.APIKey)
	resp, err := l.cfg.Client.Do(r)
	if err != nil {
		return fmt.Errorf("openai: %w", err)
	}
	_, _ = io.Copy(io.Discard, io.LimitReader(resp.Body, 1<<20))
	return resp.Body.Close()
}
