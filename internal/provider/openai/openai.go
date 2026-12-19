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
	"slices"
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

type streamTiming struct {
	mu             sync.Mutex
	t0             time.Time
	connStart      time.Time
	reasoningStart time.Time
	stage          string
	tm             Timing
}

func newStreamTiming(tags state.Tags, dialect Dialect, model string) *streamTiming {
	return &streamTiming{
		t0:    time.Now(),
		stage: "llm_headers",
		tm: Timing{
			Tags:    tags,
			Dialect: dialect,
			Model:   model,
		},
	}
}

func (st *streamTiming) setThinkingParam(p string) {
	st.mu.Lock()
	st.tm.ThinkingParam = p
	st.mu.Unlock()
}

func (st *streamTiming) setErr(err error) {
	st.mu.Lock()
	st.tm.Err = err
	st.mu.Unlock()
}

func (st *streamTiming) setStage(stage string) {
	st.mu.Lock()
	st.stage = stage
	st.mu.Unlock()
}

func (st *streamTiming) recordHeaders(status int) {
	st.mu.Lock()
	st.tm.Headers = time.Since(st.t0)
	st.tm.Status = status
	st.mu.Unlock()
}

func (st *streamTiming) recordReasoning() bool {
	st.mu.Lock()
	defer st.mu.Unlock()
	if st.tm.ReasoningSeen {
		return false
	}
	st.tm.ReasoningSeen = true
	st.reasoningStart = time.Now()
	st.stage = "llm_reasoning"
	return true
}

func (st *streamTiming) recordContent() time.Duration {
	st.mu.Lock()
	defer st.mu.Unlock()
	if st.tm.FirstToken != 0 {
		return 0
	}
	st.tm.FirstToken = time.Since(st.t0)
	st.stage = "llm_stream"
	if st.tm.ReasoningSeen && st.tm.ReasoningTime == 0 && !st.reasoningStart.IsZero() {
		st.tm.ReasoningTime = time.Since(st.reasoningStart)
	}
	return st.tm.ReasoningTime
}

func (st *streamTiming) markCompleted() time.Duration {
	st.mu.Lock()
	defer st.mu.Unlock()
	st.tm.CompletedOK = true
	return st.tm.ReasoningTime
}

func (st *streamTiming) clientTrace() *httptrace.ClientTrace {
	return &httptrace.ClientTrace{
		GetConn: func(string) {
			st.mu.Lock()
			st.connStart = time.Now()
			st.mu.Unlock()
		},
		GotConn: func(i httptrace.GotConnInfo) {
			st.mu.Lock()
			defer st.mu.Unlock()
			st.tm.ReusedConn = i.Reused
			if !i.Reused {
				st.tm.Connect = time.Since(st.connStart)
			}
		},
	}
}

func (st *streamTiming) report(ctx context.Context, onTiming func(Timing)) {
	if onTiming == nil {
		return
	}
	st.mu.Lock()
	if st.tm.ReasoningSeen && st.tm.ReasoningTime == 0 && !st.reasoningStart.IsZero() {
		st.tm.ReasoningTime = time.Since(st.reasoningStart)
	}
	if ctx.Err() != nil && !st.tm.CompletedOK {
		st.tm.CancelStage = st.stage
		if st.tm.Err == nil {
			st.tm.Err = ctx.Err()
		}
	}
	st.tm.Total = time.Since(st.t0)
	out := st.tm
	st.mu.Unlock()
	onTiming(out)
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
	defer resp.Body.Close()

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

func openResponseBody(resp *http.Response) (io.Reader, func(), error) {
	if resp.Header.Get("Content-Encoding") == "gzip" && !resp.Uncompressed {
		// We asked for identity, but a server may compress anyway; Go only
		// decodes transparently when it set the header itself.
		zr, err := gzip.NewReader(resp.Body)
		if err != nil {
			return nil, func() {}, err
		}
		return zr, func() { _ = zr.Close() }, nil
	}
	return resp.Body, func() {}, nil
}

type toolCallAccum struct {
	id   string
	name string
	args strings.Builder
}

type toolCallAccumulator struct {
	byIndex map[int]*toolCallAccum
}

func (a *toolCallAccumulator) add(deltas []chatToolCallDelta) {
	if a.byIndex == nil {
		a.byIndex = make(map[int]*toolCallAccum, len(deltas))
	}
	for _, d := range deltas {
		acc, ok := a.byIndex[d.Index]
		if !ok {
			acc = &toolCallAccum{}
			a.byIndex[d.Index] = acc
		}
		if d.ID != "" {
			acc.id = d.ID
		}
		if d.Function.Name != "" {
			acc.name += d.Function.Name
		}
		if d.Function.Arguments != "" {
			acc.args.WriteString(d.Function.Arguments)
		}
	}
}

func (a *toolCallAccumulator) hasAny() bool {
	return len(a.byIndex) > 0
}

func (a *toolCallAccumulator) flush() []provider.ToolCall {
	if len(a.byIndex) == 0 {
		return nil
	}
	indices := make([]int, 0, len(a.byIndex))
	for idx := range a.byIndex {
		indices = append(indices, idx)
	}
	slices.Sort(indices)
	out := make([]provider.ToolCall, 0, len(indices))
	for _, idx := range indices {
		acc := a.byIndex[idx]
		out = append(out, provider.ToolCall{
			ID:        acc.id,
			Name:      acc.name,
			Arguments: acc.args.String(),
		})
	}
	clear(a.byIndex)
	return out
}

func readSSEStream(ctx context.Context, body io.Reader, st *streamTiming, emit func(provider.LLMChunk)) {
	sc := bufio.NewScanner(body)
	sc.Buffer(make([]byte, 64*1024), 1<<20)
	finished := false
	emittedFinal := false
	var acc toolCallAccumulator
	for sc.Scan() {
		line := sc.Text()
		if !strings.HasPrefix(line, "data:") {
			continue // blank separators, comments, event: lines
		}
		payload := strings.TrimSpace(strings.TrimPrefix(line, "data:"))
		if payload == "[DONE]" {
			if !emittedFinal {
				emit(provider.LLMChunk{Final: true, ToolCalls: acc.flush(), ReasoningDur: st.markCompleted()})
			}
			return
		}
		var ck chatChunk
		if json.Unmarshal([]byte(payload), &ck) != nil {
			continue
		}
		if ck.Error != nil {
			streamErr := fmt.Errorf("openai: %s", ck.Error.Message)
			st.setErr(streamErr)
			emit(provider.LLMChunk{Err: streamErr})
			return
		}
		fin, tcDone := emitChoices(&ck, st, &acc, emit)
		if fin {
			finished = true
		}
		if tcDone && acc.hasAny() && !emittedFinal {
			emittedFinal = true
			emit(provider.LLMChunk{Final: true, ToolCalls: acc.flush(), ReasoningDur: st.markCompleted()})
		}
	}

	if emittedFinal {
		return
	}
	finishSSEStream(ctx, finished, sc.Err(), st, &acc, emit)
}

func emitChoices(ck *chatChunk, st *streamTiming, acc *toolCallAccumulator, emit func(provider.LLMChunk)) (finished, toolCallsDone bool) {
	for _, ch := range ck.Choices {
		if ch.Delta.ReasoningContent != "" && st.recordReasoning() {
			emit(provider.LLMChunk{Reasoning: true})
		}
		if ch.Delta.Content != "" {
			emit(provider.LLMChunk{Text: ch.Delta.Content, ReasoningDur: st.recordContent()})
		}
		if len(ch.Delta.ToolCalls) > 0 {
			st.recordContent()
			acc.add(ch.Delta.ToolCalls)
		}
		if ch.FinishReason != nil {
			finished = true
			if *ch.FinishReason == "tool_calls" {
				toolCallsDone = true
			}
		}
	}
	return finished, toolCallsDone
}

func finishSSEStream(ctx context.Context, finished bool, scanErr error, st *streamTiming, acc *toolCallAccumulator, emit func(provider.LLMChunk)) {
	switch {
	case ctx.Err() != nil:
		st.setErr(ctx.Err())
	case finished:
		emit(provider.LLMChunk{Final: true, ToolCalls: acc.flush(), ReasoningDur: st.markCompleted()})
	default:
		if scanErr == nil {
			scanErr = io.ErrUnexpectedEOF
		}
		streamErr := fmt.Errorf("openai: stream ended early: %w", scanErr)
		st.setErr(streamErr)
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
