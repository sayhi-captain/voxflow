package replay

import (
	"context"
	"sort"

	"github.com/sayhi-captain/voxflow/eval/dataset"
	"github.com/sayhi-captain/voxflow/internal/clock"
	"github.com/sayhi-captain/voxflow/internal/provider"
)

// ASREvent is one timestamped transcript event for deterministic offline replay.
type ASREvent struct {
	AtMs       int64   `json:"at_ms"`
	Text       string  `json:"text"`
	Final      bool    `json:"final"`
	Language   string  `json:"language,omitempty"`
	Confidence float64 `json:"confidence,omitempty"`
}

const (
	// DefaultASRPartialDelayMs simulates streaming ASR interim transcript arrival
	// after a speech pause begins.
	DefaultASRPartialDelayMs int64 = 80
	// DefaultASRFinalDelayMs simulates streaming ASR finalization after silence
	// onset, applied identically to mid-turn pauses and true EOT spans so replay
	// does not leak ground-truth labels to INFER_TEXT_EOU_ON_PARTIAL=0.
	DefaultASRFinalDelayMs int64 = 250
)

// ASREventsFromAnnotation derives realistic, leak-free streaming replay
// transcript events from annotation spans that carry non-empty Text
// (excluding "ambiguous" flags).
func ASREventsFromAnnotation(ann *dataset.Annotation) []ASREvent {
	return ASREventsFromAnnotationWithDelays(ann, DefaultASRPartialDelayMs, DefaultASRFinalDelayMs)
}

// ASREventsFromAnnotationWithDelays derives streaming partial and final ASR
// events using uniform delays for both mid-turn pauses and true EOT spans.
func ASREventsFromAnnotationWithDelays(ann *dataset.Annotation, partialDelayMs, finalDelayMs int64) []ASREvent {
	if ann == nil {
		return nil
	}
	if partialDelayMs < 0 {
		partialDelayMs = 0
	}
	if finalDelayMs < partialDelayMs {
		finalDelayMs = partialDelayMs
	}
	var evs []ASREvent
	for _, sp := range ann.Spans {
		if sp.Text == "" || sp.Text == "ambiguous" {
			continue
		}
		anchor := sp.StartMs
		if sp.Type == dataset.SpanEOT && sp.EndMs > anchor {
			anchor = sp.EndMs
		}
		evs = append(evs, ASREvent{
			AtMs:     anchor + partialDelayMs,
			Text:     sp.Text,
			Final:    false,
			Language: ann.Lang,
		})
		if sp.Type == dataset.SpanEOT || (sp.EndMs-sp.StartMs) >= finalDelayMs {
			evs = append(evs, ASREvent{
				AtMs:     anchor + finalDelayMs,
				Text:     sp.Text,
				Final:    true,
				Language: ann.Lang,
			})
		}
	}
	sort.SliceStable(evs, func(i, j int) bool { return evs[i].AtMs < evs[j].AtMs })
	return evs
}

// ReplayASR feeds timestamped transcripts deterministically as sample time advances.
type ReplayASR struct {
	events []ASREvent
	cursor int
	ch     chan provider.ASRResult
}

var _ provider.StreamingASR = (*ReplayASR)(nil)

// NewReplayASR constructs a ReplayASR sorted by AtMs.
func NewReplayASR(events []ASREvent) *ReplayASR {
	cp := append([]ASREvent(nil), events...)
	sort.SliceStable(cp, func(i, j int) bool { return cp[i].AtMs < cp[j].AtMs })
	return &ReplayASR{
		events: cp,
		ch:     make(chan provider.ASRResult),
	}
}

// Push implements provider.StreamingASR.
func (*ReplayASR) Push([]byte, int64) error { return nil }

// Finalize implements provider.StreamingASR.
func (*ReplayASR) Finalize(context.Context) error { return nil }

// Results implements provider.StreamingASR.
func (r *ReplayASR) Results() <-chan provider.ASRResult {
	return r.ch
}

// PopDue returns all events with AtMs <= nowSamples (in chronological order).
func (r *ReplayASR) PopDue(nowSamples int64) []provider.ASRResult {
	var out []provider.ASRResult
	for r.cursor < len(r.events) {
		ev := r.events[r.cursor]
		atSamples := clock.MsToSamples(ev.AtMs)
		if atSamples > nowSamples {
			break
		}
		r.cursor++
		out = append(out, provider.ASRResult{
			Text:       ev.Text,
			Final:      ev.Final,
			EndSamples: atSamples,
			Confidence: ev.Confidence,
			Language:   ev.Language,
		})
	}
	return out
}
