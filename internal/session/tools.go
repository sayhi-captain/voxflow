package session

import (
	"context"
	"errors"
	"fmt"
	"log/slog"
	"strings"
	"sync"
	"time"

	"github.com/sayhi-captain/voxflow/internal/provider"
	"github.com/sayhi-captain/voxflow/internal/telemetry"
)

const defaultMaxToolRounds = 4

var (
	errNoToolExecutor = errors.New("llm requested tool calls but no ToolExecutor is configured")
	errMaxToolRounds  = errors.New("llm exceeded maximum tool calling rounds")
)

func resolveMaxToolRounds(n int) int {
	if n <= 0 {
		return defaultMaxToolRounds
	}
	return n
}

type toolExecResult struct {
	output string
}

func (s *Session) handleToolCalls(gen uint64, c provider.LLMChunk) {
	s.mu.Lock()
	if s.closed || !s.id.AcceptAgent(gen) {
		s.mu.Unlock()
		return
	}
	if c.Err != nil {
		s.failGenLocked(gen, "llm", c.Err)
		s.mu.Unlock()
		return
	}
	if s.d.ToolExecutor == nil {
		s.failGenLocked(gen, "tool", errNoToolExecutor)
		s.mu.Unlock()
		return
	}
	if s.toolRound >= s.maxToolRounds {
		s.failGenLocked(gen, "tool", errMaxToolRounds)
		s.mu.Unlock()
		return
	}
	if c.Text != "" {
		clean, foundMarker := s.stripEndCallMarkerLocked(c.Text, c.Final)
		if c.EndCall || foundMarker {
			s.endCallPending = true
		}
		s.reply.WriteString(clean)
	}
	assistantContent := strings.TrimSpace(s.reply.String())
	s.reply.Reset()
	s.markerBuf = ""

	s.toolRound++
	round := s.toolRound
	s.genStage = "tool_call"
	ctx := s.genCtx
	glog := s.genLog
	exec := s.d.ToolExecutor
	calls := append([]provider.ToolCall(nil), c.ToolCalls...)
	now := s.now()
	for _, tc := range calls {
		s.emit(telemetry.ToolCallStarted, now, gen, 0, map[string]any{
			"round":        round,
			"tool_call_id": tc.ID,
			"tool_name":    tc.Name,
		})
	}
	s.mu.Unlock()

	go s.runToolRound(gen, round, ctx, glog, exec, assistantContent, calls)
}

func (s *Session) runToolRound(
	gen uint64,
	round int,
	ctx context.Context,
	glog *slog.Logger,
	exec provider.ToolExecutor,
	assistantContent string,
	calls []provider.ToolCall,
) {
	results := make([]toolExecResult, len(calls))
	var wg sync.WaitGroup
	wg.Add(len(calls))
	for i, tc := range calls {
		go func(idx int, call provider.ToolCall) {
			defer wg.Done()
			if glog != nil {
				glog.LogAttrs(ctx, slog.LevelInfo, "tool_call_started",
					slog.Int("round", round),
					slog.String("tool_call_id", call.ID),
					slog.String("tool_name", call.Name),
				)
			}
			start := time.Now()
			out, err := exec.Execute(ctx, call)
			durMs := float64(time.Since(start).Microseconds()) / 1000.0

			if ctx.Err() != nil || errors.Is(err, context.Canceled) || errors.Is(err, context.DeadlineExceeded) {
				cancelErr := err
				if cancelErr == nil {
					cancelErr = ctx.Err()
				}
				if glog != nil {
					glog.LogAttrs(ctx, slog.LevelWarn, "tool_call_cancelled",
						slog.Int("round", round),
						slog.String("tool_call_id", call.ID),
						slog.String("tool_name", call.Name),
						slog.Float64("duration_ms", round1(durMs)),
						slog.String("error", cancelErr.Error()),
					)
				}
				return
			}

			if err != nil {
				results[idx] = toolExecResult{output: fmt.Sprintf("error: %s", err.Error())}
			} else {
				results[idx] = toolExecResult{output: out}
			}
			if glog != nil {
				attrs := []slog.Attr{
					slog.Int("round", round),
					slog.String("tool_call_id", call.ID),
					slog.String("tool_name", call.Name),
					slog.Float64("duration_ms", round1(durMs)),
					slog.Bool("ok", err == nil),
				}
				if err != nil {
					attrs = append(attrs, slog.String("error", err.Error()))
				}
				glog.LogAttrs(ctx, slog.LevelInfo, "tool_call_completed", attrs...)
			}
		}(i, tc)
	}
	wg.Wait()

	s.mu.Lock()
	if s.closed || !s.id.AcceptAgent(gen) || ctx.Err() != nil {
		s.mu.Unlock()
		return
	}
	s.hist = append(s.hist, provider.Message{
		Role:      "assistant",
		Content:   assistantContent,
		ToolCalls: calls,
	})
	for i, tc := range calls {
		s.hist = append(s.hist, provider.Message{
			Role:       "tool",
			Content:    results[i].output,
			ToolCallID: tc.ID,
		})
	}
	s.genStage = "llm_headers"
	req := s.buildLLMRequestLocked(s.id.Turn(), gen, s.userText, false, s.toolRound < s.maxToolRounds)
	s.mu.Unlock()

	sink := func(c provider.LLMChunk) { s.onLLM(gen, c) }
	if err := s.d.LLM.Generate(ctx, req, sink); err != nil {
		sink(provider.LLMChunk{Err: err})
	}
}
