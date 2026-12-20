package openai

import (
	"context"
	"net/http/httptrace"
	"sync"
	"time"

	"github.com/sayhi-captain/voxflow/internal/state"
)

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
