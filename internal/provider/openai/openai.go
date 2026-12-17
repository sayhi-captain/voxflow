// Package openai implements provider.LLM over the Chat Completions streaming
// API (POST {base}/chat/completions with stream=true, server-sent events).
//
// Wire format note: this follows the long-standing SSE shape
// (`data: {"choices":[{"delta":{"content":"..."}}]}` ... `data: [DONE]`). The
// current reference page could not be fetched while building this, so confirm
// the request fields against it when running against the live API.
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
	"net/http"
	"net/http/httptrace"
	"strings"
	"sync"
	"time"

	"github.com/sayhi-captain/voxflow/internal/provider"
)

const DefaultBaseURL = "https://api.openai.com/v1"

// Config selects the endpoint and model. APIKey and Model are required; the
// model is deliberately not defaulted because model names are retired over time.
type Config struct {
	APIKey  string
	Model   string
	BaseURL string       // default DefaultBaseURL
	Client  *http.Client // default http.DefaultClient (honours HTTPS_PROXY)
	// OnTiming, if set, is called once per request (from the reader goroutine)
	// with a latency breakdown, so slow first tokens can be attributed to
	// connection setup, server queueing or generation.
	OnTiming func(Timing)
	// AllowCompression lets the client negotiate gzip. Off by default: a
	// compressed SSE stream can be held back by a proxy/CDN until a buffer
	// fills, delaying the first token behind the response headers.
	AllowCompression bool
}

// Timing is the latency breakdown of one streamed request. All durations are
// measured from the moment the request was handed to the HTTP client.
type Timing struct {
	ReusedConn  bool          // an idle keep-alive connection was reused
	Connect     time.Duration // DNS + TCP + TLS (0 when reused)
	Headers     time.Duration // until the response status line arrived
	FirstToken  time.Duration // until the first non-empty content delta
	Total       time.Duration // until the stream ended
	Status      int
	CompletedOK bool
}

// LLM streams replies.
type LLM struct{ cfg Config }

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
	return &LLM{cfg: cfg}, nil
}

type chatMessage struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}

type chatRequest struct {
	Model    string        `json:"model"`
	Messages []chatMessage `json:"messages"`
	Stream   bool          `json:"stream"`
}

type chatChunk struct {
	Choices []struct {
		Delta struct {
			Content string `json:"content"`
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
	body, err := json.Marshal(chatRequest{Model: l.cfg.Model, Messages: msgs, Stream: true})
	if err != nil {
		return err
	}
	hr, err := http.NewRequestWithContext(ctx, http.MethodPost, strings.TrimRight(l.cfg.BaseURL, "/")+"/chat/completions", bytes.NewReader(body))
	if err != nil {
		return err
	}
	hr.Header.Set("Authorization", "Bearer "+l.cfg.APIKey)
	hr.Header.Set("Content-Type", "application/json")
	hr.Header.Set("Accept", "text/event-stream")
	if !l.cfg.AllowCompression {
		hr.Header.Set("Accept-Encoding", "identity")
	}

	go func() {
		emit := func(c provider.LLMChunk) {
			if ctx.Err() == nil {
				sink(c)
			}
		}
		var tm Timing
		t0 := time.Now()
		if l.cfg.OnTiming != nil {
			var mu sync.Mutex
			var connStart time.Time
			trace := &httptrace.ClientTrace{
				GetConn: func(string) { mu.Lock(); connStart = time.Now(); mu.Unlock() },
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
			defer func() {
				mu.Lock()
				tm.Total = time.Since(t0)
				out := tm
				mu.Unlock()
				l.cfg.OnTiming(out)
			}()
		}
		resp, err := l.cfg.Client.Do(hr)
		if err != nil {
			emit(provider.LLMChunk{Err: fmt.Errorf("openai: %w", err)})
			return
		}
		defer resp.Body.Close()
		tm.Headers = time.Since(t0)
		tm.Status = resp.StatusCode
		if resp.StatusCode != http.StatusOK {
			b, _ := io.ReadAll(io.LimitReader(resp.Body, 1024))
			emit(provider.LLMChunk{Err: fmt.Errorf("openai: %s: %s", resp.Status, strings.TrimSpace(string(b)))})
			return
		}
		var body io.Reader = resp.Body
		if resp.Header.Get("Content-Encoding") == "gzip" && !resp.Uncompressed {
			// We asked for identity, but a server may compress anyway; Go only
			// decodes transparently when it set the header itself.
			zr, err := gzip.NewReader(resp.Body)
			if err != nil {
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
				tm.CompletedOK = true
				emit(provider.LLMChunk{Final: true})
				return
			}
			var ck chatChunk
			if json.Unmarshal([]byte(payload), &ck) != nil {
				continue
			}
			if ck.Error != nil {
				emit(provider.LLMChunk{Err: fmt.Errorf("openai: %s", ck.Error.Message)})
				return
			}
			for _, ch := range ck.Choices {
				if ch.Delta.Content != "" {
					if tm.FirstToken == 0 {
						tm.FirstToken = time.Since(t0)
					}
					emit(provider.LLMChunk{Text: ch.Delta.Content})
				}
				if ch.FinishReason != nil {
					finished = true
				}
			}
		}
		switch {
		case ctx.Err() != nil:
		case finished:
			tm.CompletedOK = true
			emit(provider.LLMChunk{Final: true})
		default:
			err := sc.Err()
			if err == nil {
				err = io.ErrUnexpectedEOF
			}
			emit(provider.LLMChunk{Err: fmt.Errorf("openai: stream ended early: %w", err)})
		}
	}()
	return nil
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
