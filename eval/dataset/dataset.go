// Package dataset loads annotated audio sets (design 7.4): the annotation
// schema, dataset manifests and the dataset hash recorded in run manifests.
package dataset

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"sort"
)

// Span types (design 7.3).
const (
	SpanEOT         = "eot"
	SpanPause       = "pause"
	SpanBackchannel = "backchannel"
	SpanInterrupt   = "interrupt"
	SpanNoise       = "noise"
)

// Span marks a labeled time interval or point event in an audio file.
type Span struct {
	Type    string `json:"type"`
	StartMs int64  `json:"start_ms"`
	EndMs   int64  `json:"end_ms"`
	Text    string `json:"text,omitempty"`
}

// Annotation holds the ground-truth spans for one audio file.
type Annotation struct {
	Audio string `json:"audio"`
	Lang  string `json:"lang"`
	Spans []Span `json:"spans"`
}

// Validate checks the structural rules of the schema and guide.
func (a *Annotation) Validate() error {
	var errs []error
	if a.Audio == "" {
		errs = append(errs, errors.New("audio is required"))
	}
	if a.Lang == "" {
		errs = append(errs, errors.New("lang is required"))
	}
	for i, s := range a.Spans {
		switch s.Type {
		case SpanEOT:
			if s.StartMs != s.EndMs {
				errs = append(errs, fmt.Errorf("span %d: eot must be a point (start_ms == end_ms)", i))
			}
		case SpanPause, SpanBackchannel, SpanInterrupt, SpanNoise:
			if s.EndMs <= s.StartMs {
				errs = append(errs, fmt.Errorf("span %d (%s): end_ms must exceed start_ms", i, s.Type))
			}
		default:
			errs = append(errs, fmt.Errorf("span %d: unknown type %q", i, s.Type))
		}
		if s.StartMs < 0 {
			errs = append(errs, fmt.Errorf("span %d: negative start_ms", i))
		}
	}
	return errors.Join(errs...)
}

// Of returns the spans of the given type in file order.
func (a *Annotation) Of(typ string) []Span {
	var out []Span
	for _, s := range a.Spans {
		if s.Type == typ {
			out = append(out, s)
		}
	}
	return out
}

// Item references one annotated audio entry inside a dataset manifest.
type Item struct {
	ID         string `json:"id"`
	Annotation string `json:"annotation"` // relative to the manifest
}

// Manifest describes a collection of annotated audio items and its content hash.
type Manifest struct {
	Name      string `json:"name"`
	Lang      string `json:"lang"`
	Synthetic bool   `json:"synthetic"`
	Items     []Item `json:"items"`

	// Populated by LoadManifest.
	Dir  string `json:"-"`
	Hash string `json:"-"`
}

// Loaded is one resolved item.
type Loaded struct {
	ID        string
	AudioPath string
	Ann       *Annotation
}

// LoadAnnotation reads and validates a single JSON annotation file.
func LoadAnnotation(path string) (*Annotation, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var a Annotation
	dec := json.NewDecoder(bytesReader(b))
	dec.DisallowUnknownFields()
	if err := dec.Decode(&a); err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	if err := a.Validate(); err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	return &a, nil
}

// LoadManifest reads a manifest and hashes the dataset (annotation + audio
// bytes in item-id order, with ids and lengths mixed in).
func LoadManifest(path string) (*Manifest, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var m Manifest
	if err := json.Unmarshal(b, &m); err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	if len(m.Items) == 0 {
		return nil, fmt.Errorf("%s: no items", path)
	}
	m.Dir = filepath.Dir(path)
	sort.Slice(m.Items, func(i, j int) bool { return m.Items[i].ID < m.Items[j].ID })

	h := sha256.New()
	for _, it := range m.Items {
		ld, err := m.Resolve(it)
		if err != nil {
			return nil, err
		}
		annBytes, _ := os.ReadFile(filepath.Join(m.Dir, it.Annotation))
		audioBytes, err := os.ReadFile(ld.AudioPath)
		if err != nil {
			return nil, err
		}
		_, _ = fmt.Fprintf(h, "%s\x00%d\x00", it.ID, len(annBytes))
		h.Write(annBytes)
		_, _ = fmt.Fprintf(h, "%d\x00", len(audioBytes))
		h.Write(audioBytes)
	}
	m.Hash = hex.EncodeToString(h.Sum(nil))
	return &m, nil
}

// Resolve loads an item's annotation and locates its audio.
func (m *Manifest) Resolve(it Item) (Loaded, error) {
	annPath := filepath.Join(m.Dir, it.Annotation)
	ann, err := LoadAnnotation(annPath)
	if err != nil {
		return Loaded{}, err
	}
	return Loaded{ID: it.ID, AudioPath: filepath.Join(filepath.Dir(annPath), ann.Audio), Ann: ann}, nil
}
