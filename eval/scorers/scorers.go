// Package scorers computes the design 7.3 metrics from an annotated file and
// the event timeline a run produced for it.
package scorers

import (
	"github.com/sayhi-captain/voxflow/eval/dataset"
	"github.com/sayhi-captain/voxflow/internal/clock"
	"github.com/sayhi-captain/voxflow/internal/telemetry"
)

// Input is one scored file.
type Input struct {
	Ann    *dataset.Annotation
	Events []telemetry.Event
	// WMinMs is the W_min used in excess_wait (design 7.3).
	WMinMs float64
	// TIntMs is the cancel window for barge-in metrics (default 1000).
	TIntMs float64
}

// FileScore holds raw per-file counts and samples so files can be pooled.
type FileScore struct {
	PauseSpans      int
	PrematureAudio  int // first agent audio inside a pause span (PIR numerator)
	PrematureCommit int // EOU commit inside a pause span (diagnostic)

	EOTSpans       int
	NoResponse     int       // eot with no later first-audio
	ResponseGapsMs []float64 // first_agent_audio_ts - true_eot_ts
	ExcessWaitMs   []float64 // max(0, commit_ts - true_eot_ts - W_min)

	QuietSpans    int // backchannel/noise spans that began during agent speech
	FalseBargeIns int // ... of which caused a TTSCancelled within TInt

	InterruptSpans    int
	InterruptsStopped int       // caused a TTSCancelled within TInt
	TimeToStopMs      []float64 // cancel_ts - interrupt_start_ms for stopped interrupts

	PendingTotal   int // InterruptPending events observed during quiet spans (false-interrupt candidates)
	PendingResumed int // ... of which resolved via BackchannelFiltered (resumed playback)
}

type interval struct{ from, to float64 }

func ms(ts int64) float64 { return clock.SamplesToMs(ts) }

// ScoreFile evaluates one file.
func ScoreFile(in Input) FileScore {
	tInt := in.TIntMs
	if tInt <= 0 {
		tInt = 1000
	}

	var audioMs, commitMs, cancelMs, pendingMs, resumedMs []float64
	var speaking []interval
	open := -1.0
	for _, e := range in.Events {
		t := ms(e.TsSamples)
		switch e.Type {
		case telemetry.TTSFirstAudio:
			audioMs = append(audioMs, t)
			if open < 0 {
				open = t
			}
		case telemetry.TurnCommitted:
			commitMs = append(commitMs, t)
		case telemetry.InterruptPending:
			pendingMs = append(pendingMs, t)
		case telemetry.BackchannelFiltered:
			resumedMs = append(resumedMs, t)
		case telemetry.TTSCompleted, telemetry.TTSCancelled:
			if e.Type == telemetry.TTSCancelled && e.Payload["reason"] != "late_continuation" {
				cancelMs = append(cancelMs, t)
			}
			if open >= 0 {
				speaking = append(speaking, interval{open, t})
				open = -1
			}
		}
	}
	if open >= 0 {
		speaking = append(speaking, interval{open, 1e18})
	}
	agentSpeakingAt := func(t float64) bool {
		for _, iv := range speaking {
			if t >= iv.from && t < iv.to {
				return true
			}
		}
		return false
	}
	anyIn := func(xs []float64, lo, hi float64) bool {
		for _, x := range xs {
			if x >= lo && x < hi {
				return true
			}
		}
		return false
	}
	firstAtOrAfter := func(xs []float64, t float64) (float64, bool) {
		for _, x := range xs {
			if x >= t {
				return x, true
			}
		}
		return 0, false
	}

	var fs FileScore
	for _, sp := range in.Ann.Spans {
		start, end := float64(sp.StartMs), float64(sp.EndMs)
		switch sp.Type {
		case dataset.SpanPause:
			fs.PauseSpans++
			if anyIn(audioMs, start, end) {
				fs.PrematureAudio++
			}
			if anyIn(commitMs, start, end) {
				fs.PrematureCommit++
			}
		case dataset.SpanEOT:
			fs.EOTSpans++
			a, ok := firstAtOrAfter(audioMs, end)
			if !ok {
				fs.NoResponse++
				continue
			}
			fs.ResponseGapsMs = append(fs.ResponseGapsMs, a-end)
			if c, ok := firstAtOrAfter(commitMs, end); ok {
				ex := c - end - in.WMinMs
				if ex < 0 {
					ex = 0
				}
				fs.ExcessWaitMs = append(fs.ExcessWaitMs, ex)
			}
		case dataset.SpanBackchannel, dataset.SpanNoise:
			if !agentSpeakingAt(start) {
				continue
			}
			fs.QuietSpans++
			if anyIn(pendingMs, start, start+tInt) {
				fs.PendingTotal++
				if anyIn(resumedMs, start, start+tInt+1000) && !anyIn(cancelMs, start, start+tInt) {
					fs.PendingResumed++
				}
			}
			if anyIn(cancelMs, start, start+tInt) {
				fs.FalseBargeIns++
			}
		case dataset.SpanInterrupt:
			fs.InterruptSpans++
			if c, ok := firstAtOrAfter(cancelMs, start); ok && c < start+tInt {
				fs.InterruptsStopped++
				fs.TimeToStopMs = append(fs.TimeToStopMs, c-start)
			}
		}
	}
	return fs
}

// Summary pools per-file scores. Ratio fields are nil when the denominator is
// zero (JSON cannot carry NaN).
type Summary struct {
	Files int `json:"files"`

	PauseSpans int      `json:"pause_spans"`
	PIR        *float64 `json:"pir"`
	PIRCommit  *float64 `json:"pir_commit"`

	EOTSpans       int      `json:"eot_spans"`
	NoResponse     int      `json:"no_response"`
	ResponseGapP50 *float64 `json:"response_gap_p50_ms"`
	ResponseGapP95 *float64 `json:"response_gap_p95_ms"`
	ExcessWaitP50  *float64 `json:"excess_wait_p50_ms"`
	ExcessWaitP95  *float64 `json:"excess_wait_p95_ms"`

	QuietSpans               int      `json:"quiet_spans"`
	FBR                      *float64 `json:"false_barge_in_rate"`
	InterruptSpans           int      `json:"interrupt_spans"`
	InterruptionRecall       *float64 `json:"interruption_recall"`
	TimeToStopP50            *float64 `json:"time_to_stop_p50_ms,omitempty"`
	TimeToStopP95            *float64 `json:"time_to_stop_p95_ms,omitempty"`
	PendingTotal             int      `json:"pending_total,omitempty"`
	PendingResumed           int      `json:"pending_resumed,omitempty"`
	FalseInterruptResumeRate *float64 `json:"false_interrupt_resume_rate,omitempty"`
}

func ratio(n, d int) *float64 {
	if d == 0 {
		return nil
	}
	v := float64(n) / float64(d)
	return &v
}

func pct(xs []float64, q float64) *float64 {
	if len(xs) == 0 {
		return nil
	}
	v := telemetry.Percentile(xs, q)
	return &v
}

// Aggregate pools files.
func Aggregate(files []FileScore) Summary {
	var s Summary
	var gaps, excess, ttsStop []float64
	var premAudio, premCommit, falseBI, stopped int
	for _, f := range files {
		s.Files++
		s.PauseSpans += f.PauseSpans
		premAudio += f.PrematureAudio
		premCommit += f.PrematureCommit
		s.EOTSpans += f.EOTSpans
		s.NoResponse += f.NoResponse
		gaps = append(gaps, f.ResponseGapsMs...)
		excess = append(excess, f.ExcessWaitMs...)
		s.QuietSpans += f.QuietSpans
		falseBI += f.FalseBargeIns
		s.InterruptSpans += f.InterruptSpans
		stopped += f.InterruptsStopped
		ttsStop = append(ttsStop, f.TimeToStopMs...)
		s.PendingTotal += f.PendingTotal
		s.PendingResumed += f.PendingResumed
	}
	s.PIR = ratio(premAudio, s.PauseSpans)
	s.PIRCommit = ratio(premCommit, s.PauseSpans)
	s.ResponseGapP50, s.ResponseGapP95 = pct(gaps, 0.5), pct(gaps, 0.95)
	s.ExcessWaitP50, s.ExcessWaitP95 = pct(excess, 0.5), pct(excess, 0.95)
	s.FBR = ratio(falseBI, s.QuietSpans)
	s.InterruptionRecall = ratio(stopped, s.InterruptSpans)
	s.TimeToStopP50, s.TimeToStopP95 = pct(ttsStop, 0.5), pct(ttsStop, 0.95)
	s.FalseInterruptResumeRate = ratio(s.PendingResumed, s.PendingTotal)
	return s
}
