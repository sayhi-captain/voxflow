package replay

import (
	"context"
	"encoding/json"
	"os"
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

// LoadASREvents reads a JSON array of ASREvent from path and sorts it by AtMs.
func LoadASREvents(path string) ([]ASREvent, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var evs []ASREvent
	if err := json.Unmarshal(b, &evs); err != nil {
		return nil, err
	}
	sort.SliceStable(evs, func(i, j int) bool { return evs[i].AtMs < evs[j].AtMs })
	return evs, nil
}

// ASREventsFromAnnotation derives deterministic replay transcript events from
// annotation spans that carry non-empty Text (excluding "ambiguous" flags).
func ASREventsFromAnnotation(ann *dataset.Annotation) []ASREvent {
	if ann == nil {
		return nil
	}
	var evs []ASREvent
	for _, sp := range ann.Spans {
		if sp.Text == "" || sp.Text == "ambiguous" {
			continue
		}
		at := sp.StartMs
		if sp.Type == dataset.SpanEOT {
			at = sp.EndMs
		}
		evs = append(evs, ASREvent{
			AtMs:     at,
			Text:     sp.Text,
			Final:    sp.Type == dataset.SpanEOT,
			Language: ann.Lang,
		})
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

func (*ReplayASR) Push([]byte, int64) error       { return nil }
func (*ReplayASR) Finalize(context.Context) error { return nil }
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
