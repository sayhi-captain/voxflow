package session

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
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
	defaultMaxToolRounds      = 4
	defaultToolTimeout        = 10 * time.Second
	maxSideEffectSummaryRunes = 160
)

var (
	errNoToolExecutor = errors.New("llm requested tool calls but no ToolExecutor is configured")
	errMaxToolRounds  = errors.New("llm exceeded maximum tool calling rounds")
)

type sideEffectAudit struct {
	name           string
	idempotencyKey string
	outcome        string // "completed" or "timed_out"
	summary        string
}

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

// canonicalToolArgs normalizes JSON tool arguments so semantically identical
// argument objects with different key ordering or whitespace hash identically.
func canonicalToolArgs(raw string) string {
	trimmed := strings.TrimSpace(raw)
	if trimmed == "" {
		return ""
	}
	var v any
	if err := json.Unmarshal([]byte(trimmed), &v); err == nil {
		if b, mErr := json.Marshal(v); mErr == nil {
			return string(b)
		}
	}
	return trimmed
}

func compactAuditSummary(s string) string {
	s = strings.Join(strings.Fields(strings.TrimSpace(s)), " ")
	runes := []rune(s)
	if len(runes) <= maxSideEffectSummaryRunes {
		return s
	}
	return string(runes[:maxSideEffectSummaryRunes]) + "..."
}

// toolIdempotencyKeyLocked derives a deterministic idempotency key from the
// call UUID, tool name, and canonicalized arguments so retries after history
// rollbacks or late continuations reuse the same key instead of duplicating
// state-mutating side effects.
func (s *Session) toolIdempotencyKeyLocked(name, arguments string) string {
	prefix := s.d.CallUUID
	if prefix == "" {
		prefix = fmt.Sprintf("s%d", s.d.ID)
	}
	sum := sha256.Sum256([]byte(name + "\x00" + canonicalToolArgs(arguments)))
	return fmt.Sprintf("%s:%s:%s", prefix, name, hex.EncodeToString(sum[:8]))
}

type toolExecResult struct {
	output   string
	ok       bool
	timedOut bool
}

type toolExecSpec struct {
	call       provider.ToolCall
	sideEffect bool
	timeout    time.Duration
}

type toolRoundReq struct {
	gen              uint64
	round            int
	log              *slog.Logger
	exec             provider.ToolExecutor
	assistantContent string
	calls            []provider.ToolCall
	specs            []toolExecSpec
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
	specs := make([]toolExecSpec, len(c.ToolCalls))
	calls := make([]provider.ToolCall, len(c.ToolCalls))
	now := s.now()
	for i, tc := range c.ToolCalls {
		td, _ := s.lookupToolDefLocked(tc.Name)
		calls[i] = tc
		execCall := tc
		if execCall.IdempotencyKey == "" {
			execCall.IdempotencyKey = s.toolIdempotencyKeyLocked(tc.Name, tc.Arguments)
		}
		specs[i] = toolExecSpec{
			call:       execCall,
			sideEffect: td.SideEffect,
			timeout:    s.resolveToolTimeoutLocked(td),
		}
		if td.SideEffect {
			s.inFlightSideEffects = append(s.inFlightSideEffects, sideEffectAudit{
				name:           execCall.Name,
				idempotencyKey: execCall.IdempotencyKey,
				outcome:        "dispatched",
			})
		}
		s.emit(telemetry.ToolCallStarted, now, gen, 0, map[string]any{
			"round":           round,
			"tool_call_id":    execCall.ID,
			"tool_name":       execCall.Name,
			"side_effect":     td.SideEffect,
			"idempotency_key": execCall.IdempotencyKey,
		})
	}
	genCtx := s.genCtx
	req := toolRoundReq{
		gen:              gen,
		round:            round,
		log:              s.genLog,
		exec:             s.d.ToolExecutor,
		assistantContent: assistantContent,
		calls:            calls,
		specs:            specs,
	}
	s.mu.Unlock()

	go s.runToolRound(genCtx, req)
}

func (s *Session) executeToolSpec(ctx context.Context, req toolRoundReq, spec toolExecSpec) toolExecResult {
	call := spec.call
	if req.log != nil {
		req.log.LogAttrs(ctx, slog.LevelInfo, "tool_call_started",
			slog.Int("round", req.round),
			slog.String("tool_call_id", call.ID),
			slog.String("tool_name", call.Name),
			slog.Bool("side_effect", spec.sideEffect),
			slog.String("idempotency_key", call.IdempotencyKey),
		)
	}
	toolCtx, toolCancel := context.WithTimeout(ctx, spec.timeout)
	defer toolCancel()

	start := time.Now()
	out, err := req.exec.Execute(toolCtx, call)
	durMs := float64(time.Since(start).Microseconds()) / 1000.0

	// Distinguish per-tool timeout (parent genCtx still active -> report
	// timeout error to LLM) from parent generation cancellation (barge-in).
	if ctx.Err() != nil || (errors.Is(err, context.Canceled) && toolCtx.Err() != context.DeadlineExceeded) {
		s.handleCancelledTool(ctx, req, spec, err, durMs)
		return toolExecResult{}
	}

	res := formatToolExecResult(spec, toolCtx.Err(), out, err)
	if req.log != nil {
		attrs := []slog.Attr{
			slog.Int("round", req.round),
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
		req.log.LogAttrs(ctx, slog.LevelInfo, "tool_call_completed", attrs...)
	}
	return res
}

func (s *Session) handleCancelledTool(ctx context.Context, req toolRoundReq, spec toolExecSpec, err error, durMs float64) {
	cancelErr := err
	if cancelErr == nil {
		cancelErr = ctx.Err()
	}
	call := spec.call
	if req.log != nil {
		req.log.LogAttrs(ctx, slog.LevelWarn, "tool_call_cancelled",
			slog.Int("round", req.round),
			slog.String("tool_call_id", call.ID),
			slog.String("tool_name", call.Name),
			slog.Bool("side_effect", spec.sideEffect),
			slog.String("idempotency_key", call.IdempotencyKey),
			slog.Float64("duration_ms", round1(durMs)),
			slog.String("error", cancelErr.Error()),
		)
	}
	// Side-effect audit notes are recorded synchronously during turn rollback
	// or barge-in (dropTurnHistoryLocked / interruptLocked) from
	// inFlightSideEffects so a slow cancelled goroutine can never append out
	// of order into a subsequent turn's history.
}

func formatToolExecResult(spec toolExecSpec, toolCtxErr error, out string, err error) toolExecResult {
	if err == nil {
		return toolExecResult{output: out, ok: true}
	}
	if errors.Is(toolCtxErr, context.DeadlineExceeded) {
		msg := fmt.Sprintf("error: tool %s timed out after %dms", spec.call.Name, spec.timeout.Milliseconds())
		if spec.sideEffect {
			msg = fmt.Sprintf("error: side-effect tool %s (idempotency_key=%s) timed out after %dms; the action may have already completed on the remote system — verify status before retrying", spec.call.Name, spec.call.IdempotencyKey, spec.timeout.Milliseconds())
		}
		return toolExecResult{output: msg, timedOut: true}
	}
	return toolExecResult{output: fmt.Sprintf("error: %s", err.Error())}
}

func (s *Session) runToolRound(ctx context.Context, req toolRoundReq) {
	results := make([]toolExecResult, len(req.specs))
	var wg sync.WaitGroup
	wg.Add(len(req.specs))
	for i, sp := range req.specs {
		go func(idx int, spec toolExecSpec) {
			defer wg.Done()
			results[idx] = s.executeToolSpec(ctx, req, spec)
		}(i, sp)
	}
	wg.Wait()

	s.mu.Lock()
	if s.closed || !s.id.AcceptAgent(req.gen) || ctx.Err() != nil {
		s.mu.Unlock()
		return
	}
	s.recordToolRoundLocked(req, results)
	s.genStage = "llm_headers"
	llmReq := s.buildLLMRequestLocked(s.id.Turn(), req.gen, s.userText, false, s.toolRound < s.maxToolRounds)
	s.mu.Unlock()

	sink := func(c provider.LLMChunk) { s.onLLM(req.gen, c) }
	if err := s.d.LLM.Generate(ctx, llmReq, sink); err != nil {
		sink(provider.LLMChunk{Err: err})
	}
}

func (s *Session) recordToolRoundLocked(req toolRoundReq, results []toolExecResult) {
	s.inFlightSideEffects = nil
	s.hist = append(s.hist, provider.Message{
		Role:      "assistant",
		Content:   req.assistantContent,
		ToolCalls: req.calls,
	})
	for i, tc := range req.calls {
		s.hist = append(s.hist, provider.Message{
			Role:       "tool",
			Content:    results[i].output,
			ToolCallID: tc.ID,
		})
		if !req.specs[i].sideEffect {
			continue
		}
		if results[i].ok {
			s.turnSideEffects = append(s.turnSideEffects, sideEffectAudit{
				name:           req.specs[i].call.Name,
				idempotencyKey: req.specs[i].call.IdempotencyKey,
				outcome:        "completed",
				summary:        compactAuditSummary(results[i].output),
			})
		} else if results[i].timedOut {
			s.turnSideEffects = append(s.turnSideEffects, sideEffectAudit{
				name:           req.specs[i].call.Name,
				idempotencyKey: req.specs[i].call.IdempotencyKey,
				outcome:        "timed_out",
			})
		}
	}
}
