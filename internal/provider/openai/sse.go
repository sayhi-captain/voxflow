package openai

import (
	"bufio"
	"compress/gzip"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"slices"
	"strings"

	"github.com/sayhi-captain/voxflow/internal/provider"
)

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
