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
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strings"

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

	go func() {
		emit := func(c provider.LLMChunk) {
			if ctx.Err() == nil {
				sink(c)
			}
		}
		resp, err := l.cfg.Client.Do(hr)
		if err != nil {
			emit(provider.LLMChunk{Err: fmt.Errorf("openai: %w", err)})
			return
		}
		defer resp.Body.Close()
		if resp.StatusCode != http.StatusOK {
			b, _ := io.ReadAll(io.LimitReader(resp.Body, 1024))
			emit(provider.LLMChunk{Err: fmt.Errorf("openai: %s: %s", resp.Status, strings.TrimSpace(string(b)))})
			return
		}
		sc := bufio.NewScanner(resp.Body)
		sc.Buffer(make([]byte, 64*1024), 1<<20)
		finished := false
		for sc.Scan() {
			line := sc.Text()
			if !strings.HasPrefix(line, "data:") {
				continue // blank separators, comments, event: lines
			}
			payload := strings.TrimSpace(strings.TrimPrefix(line, "data:"))
			if payload == "[DONE]" {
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
