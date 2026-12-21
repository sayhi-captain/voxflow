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

const (
	defaultMaxToolRounds = 4
	defaultToolTimeout   = 10 * time.Second
)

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

func (s *Session) lookupToolDefLocked(name string) (provider.ToolDef, bool) {
	for _, td := range s.d.Tools {
		if td.Name == name {
			return td, true
		}
	}
	return provider.ToolDef{}, false
}

func (s *Session) resolveToolTimeoutLocked(td provider.ToolDef) time.Duration {
	if td.TimeoutMs > 0 {
		return time.Duration(td.TimeoutMs) * time.Millisecond
	}
	if s.d.ToolTimeout > 0 {
		return s.d.ToolTimeout
	}
	return defaultToolTimeout
}

func (s *Session) toolIdempotencyKeyLocked(turn uint64, round int, callID string) string {
	prefix := s.d.CallUUID
	if prefix == "" {
		prefix = fmt.Sprintf("s%d", s.d.ID)
	}
	return fmt.Sprintf("%s:%d:%d:%s", prefix, turn, round, callID)
}

type toolExecResult struct {
	output string
}

type toolExecSpec struct {
	call       provider.ToolCall
	sideEffect bool
	timeout    time.Duration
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
	turn := s.id.Turn()
	s.genStage = "tool_call"
	ctx := s.genCtx
	glog := s.genLog
	exec := s.d.ToolExecutor
	specs := make([]toolExecSpec, len(c.ToolCalls))
	calls := make([]provider.ToolCall, len(c.ToolCalls))
	now := s.now()
	for i, tc := range c.ToolCalls {
		td, _ := s.lookupToolDefLocked(tc.Name)
		calls[i] = tc
		execCall := tc
		if execCall.IdempotencyKey == "" {
			execCall.IdempotencyKey = s.toolIdempotencyKeyLocked(turn, round, tc.ID)
		}
		specs[i] = toolExecSpec{
			call:       execCall,
			sideEffect: td.SideEffect,
			timeout:    s.resolveToolTimeoutLocked(td),
		}
		s.emit(telemetry.ToolCallStarted, now, gen, 0, map[string]any{
			"round":           round,
			"tool_call_id":    execCall.ID,
			"tool_name":       execCall.Name,
			"side_effect":     td.SideEffect,
			"idempotency_key": execCall.IdempotencyKey,
		})
	}
	s.mu.Unlock()

	go s.runToolRound(gen, round, ctx, glog, exec, assistantContent, calls, specs)
}

func (s *Session) runToolRound(
	gen uint64,
	round int,
	ctx context.Context,
	glog *slog.Logger,
	exec provider.ToolExecutor,
	assistantContent string,
	calls []provider.ToolCall,
	specs []toolExecSpec,
) {
	results := make([]toolExecResult, len(specs))
	var wg sync.WaitGroup
	wg.Add(len(specs))
	for i, sp := range specs {
		go func(idx int, spec toolExecSpec) {
			defer wg.Done()
			call := spec.call
			if glog != nil {
				glog.LogAttrs(ctx, slog.LevelInfo, "tool_call_started",
					slog.Int("round", round),
					slog.String("tool_call_id", call.ID),
					slog.String("tool_name", call.Name),
					slog.Bool("side_effect", spec.sideEffect),
					slog.String("idempotency_key", call.IdempotencyKey),
				)
			}
			toolCtx, toolCancel := context.WithTimeout(ctx, spec.timeout)
			defer toolCancel()

			start := time.Now()
			out, err := exec.Execute(toolCtx, call)
			durMs := float64(time.Since(start).Microseconds()) / 1000.0

			// Distinguish per-tool timeout (parent genCtx still active -> report
			// timeout error to LLM) from parent generation cancellation (barge-in).
			if ctx.Err() != nil || (errors.Is(err, context.Canceled) && toolCtx.Err() != context.DeadlineExceeded) {
				cancelErr := err
				if cancelErr == nil {
					cancelErr = ctx.Err()
				}
				if glog != nil {
					glog.LogAttrs(ctx, slog.LevelWarn, "tool_call_cancelled",
						slog.Int("round", round),
						slog.String("tool_call_id", call.ID),
						slog.String("tool_name", call.Name),
						slog.Bool("side_effect", spec.sideEffect),
						slog.String("idempotency_key", call.IdempotencyKey),
						slog.Float64("duration_ms", round1(durMs)),
						slog.String("error", cancelErr.Error()),
					)
				}
				if spec.sideEffect {
					// Preserve a compact audit note in conversation history so the
					// LLM knows a state-mutating call was already dispatched before
					// barge-in and avoids blindly executing it twice.
					s.mu.Lock()
					if !s.closed {
						s.hist = append(s.hist, provider.Message{
							Role:    "assistant",
							Content: fmt.Sprintf("[note: side-effect tool %s (idempotency_key=%s) was already dispatched before user interrupted; verify status before retrying]", call.Name, call.IdempotencyKey),
						})
					}
					s.mu.Unlock()
				}
				return
			}

			if err != nil {
				if errors.Is(toolCtx.Err(), context.DeadlineExceeded) {
					results[idx] = toolExecResult{output: fmt.Sprintf("error: tool %s timed out after %dms", call.Name, spec.timeout.Milliseconds())}
				} else {
					results[idx] = toolExecResult{output: fmt.Sprintf("error: %s", err.Error())}
				}
			} else {
				results[idx] = toolExecResult{output: out}
			}
			if glog != nil {
				attrs := []slog.Attr{
					slog.Int("round", round),
					slog.String("tool_call_id", call.ID),
					slog.String("tool_name", call.Name),
					slog.Bool("side_effect", spec.sideEffect),
					slog.String("idempotency_key", call.IdempotencyKey),
					slog.Float64("duration_ms", round1(durMs)),
					slog.Bool("ok", err == nil),
				}
				if err != nil {
					attrs = append(attrs, slog.String("error", err.Error()))
				}
				glog.LogAttrs(ctx, slog.LevelInfo, "tool_call_completed", attrs...)
			}
		}(i, sp)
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
