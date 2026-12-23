// Package openai implements provider.LLM over the Chat Completions streaming
// API (POST {base}/chat/completions with stream=true, server-sent events).
package openai

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"net/http/httptrace"
	"strings"
	"time"

	"github.com/sayhi-captain/voxflow/internal/provider"
	"github.com/sayhi-captain/voxflow/internal/state"
)

// DefaultBaseURL is the default OpenAI-compatible API base URL.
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
		cfg.Client = defaultHTTPClient()
	}
	tc := NewThinkingController(
		WithProvider(cfg.Provider),
		WithBaseURL(cfg.BaseURL),
		WithExtraBody(cfg.ExtraBody),
	)
	return &LLM{cfg: cfg, thinking: tc}, nil
}

// defaultHTTPClient returns a dedicated *http.Client with a larger per-host
// idle keep-alive pool than http.DefaultTransport (which defaults to 2) so
// concurrent calls reuse TLS connections to the same LLM endpoint.
func defaultHTTPClient() *http.Client {
	if base, ok := http.DefaultTransport.(*http.Transport); ok && base != nil {
		tr := base.Clone()
		tr.MaxIdleConns = 64
		tr.MaxIdleConnsPerHost = 32
		tr.IdleConnTimeout = 90 * time.Second
		return &http.Client{Transport: tr}
	}
	return http.DefaultClient
}

// Dialect returns the resolved upstream protocol dialect.
func (l *LLM) Dialect() Dialect { return l.thinking.Dialect() }

// ActiveCap reports the LLM dialect/model capability identifier.
func (l *LLM) ActiveCap() string { return string(l.Dialect()) + "/" + l.cfg.Model }

type chatTool struct {
	Type     string           `json:"type"`
	Function chatToolFunction `json:"function"`
}

type chatToolFunction struct {
	Name        string          `json:"name"`
	Description string          `json:"description,omitempty"`
	Parameters  json.RawMessage `json:"parameters,omitempty"`
}

type chatToolCall struct {
	ID       string           `json:"id"`
	Type     string           `json:"type"`
	Function chatFunctionCall `json:"function"`
}

type chatFunctionCall struct {
	Name      string `json:"name"`
	Arguments string `json:"arguments"`
}

type chatMessage struct {
	Role       string         `json:"role"`
	Content    string         `json:"content"`
	ToolCallID string         `json:"tool_call_id,omitempty"`
	ToolCalls  []chatToolCall `json:"tool_calls,omitempty"`
}

type chatToolCallDelta struct {
	Index    int    `json:"index"`
	ID       string `json:"id"`
	Type     string `json:"type"`
	Function struct {
		Name      string `json:"name"`
		Arguments string `json:"arguments"`
	} `json:"function"`
}

type chatChunk struct {
	Choices []struct {
		Delta struct {
			Content          string              `json:"content"`
			ReasoningContent string              `json:"reasoning_content"`
			ToolCalls        []chatToolCallDelta `json:"tool_calls"`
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
		cm := chatMessage{
			Role:       m.Role,
			Content:    m.Content,
			ToolCallID: m.ToolCallID,
		}
		if len(m.ToolCalls) > 0 {
			cm.ToolCalls = make([]chatToolCall, len(m.ToolCalls))
			for i, tc := range m.ToolCalls {
				cm.ToolCalls[i] = chatToolCall{
					ID:   tc.ID,
					Type: "function",
					Function: chatFunctionCall{
						Name:      tc.Name,
						Arguments: tc.Arguments,
					},
				}
			}
		}
		msgs = append(msgs, cm)
	}
	if len(req.History) == 0 && req.UserText != "" {
		msgs = append(msgs, chatMessage{Role: "user", Content: req.UserText})
	}

	var tools []chatTool
	if len(req.Tools) > 0 {
		tools = make([]chatTool, len(req.Tools))
		for i, td := range req.Tools {
			tools[i] = chatTool{
				Type: "function",
				Function: chatToolFunction{
					Name:        td.Name,
					Description: td.Description,
					Parameters:  td.Parameters,
				},
			}
		}
	}

	endpoint := strings.TrimRight(l.cfg.BaseURL, "/") + "/chat/completions"
	cacheKey := l.cfg.BaseURL + "|" + l.cfg.Model

	go func() {
		l.stream(ctx, req.Tags, endpoint, cacheKey, msgs, tools, sink)
	}()
	return nil
}

func (l *LLM) buildRequest(ctx context.Context, endpoint, cacheKey string, msgs []chatMessage, tools []chatTool) (*http.Request, string, error) {
	payload := map[string]any{
		"model":    l.cfg.Model,
		"messages": msgs,
		"stream":   true,
	}
	if len(tools) > 0 {
		payload["tools"] = tools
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

func (l *LLM) stream(ctx context.Context, tags state.Tags, endpoint, cacheKey string, msgs []chatMessage, tools []chatTool, sink func(provider.LLMChunk)) {
	emit := func(c provider.LLMChunk) {
		if ctx.Err() == nil {
			sink(c)
		}
	}

	st := newStreamTiming(tags, l.thinking.Dialect(), l.cfg.Model)
	defer st.report(ctx, l.cfg.OnTiming)

	resp, err := l.doWithRetry(ctx, endpoint, cacheKey, msgs, tools, st)
	if err != nil {
		emit(provider.LLMChunk{Err: err})
		return
	}
	if resp == nil {
		return
	}
	defer func() { _ = resp.Body.Close() }()

	st.setStage("llm_stream")

	body, closeBody, err := openResponseBody(resp)
	if err != nil {
		st.setErr(err)
		emit(provider.LLMChunk{Err: fmt.Errorf("openai: gzip: %w", err)})
		return
	}
	defer closeBody()

	readSSEStream(ctx, body, st, emit)
}

func (l *LLM) doWithRetry(ctx context.Context, endpoint, cacheKey string, msgs []chatMessage, tools []chatTool, st *streamTiming) (*http.Response, error) {
	const maxAttempts = 3
	for attempt := 0; attempt < maxAttempts; attempt++ {
		hr, thinkingParam, err := l.buildRequest(ctx, endpoint, cacheKey, msgs, tools)
		st.setThinkingParam(thinkingParam)
		if err != nil {
			st.setErr(err)
			return nil, fmt.Errorf("openai: %w", err)
		}
		if l.cfg.OnTiming != nil {
			hr = hr.WithContext(httptrace.WithClientTrace(hr.Context(), st.clientTrace()))
		}

		r, err := l.cfg.Client.Do(hr)
		if err != nil {
			st.setErr(err)
			return nil, fmt.Errorf("openai: %w", err)
		}
		st.recordHeaders(r.StatusCode)
		if r.StatusCode == http.StatusOK {
			return r, nil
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
		st.setErr(reqErr)
		return nil, reqErr
	}
	return nil, nil
}

// Warm establishes an idle TLS connection to the LLM endpoint before the first turn.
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
