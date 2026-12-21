package session

import (
	"log/slog"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"sync"
	"time"

	"github.com/sayhi-captain/voxflow/internal/audio"
	"github.com/sayhi-captain/voxflow/internal/clock"
	"github.com/sayhi-captain/voxflow/internal/state"
)

// FillerClip is one pre-synthesized 16 kHz mono PCM16 audio clip that can be
// spliced directly into playback when LLM/TTS latency exceeds FillerDelayMs.
type FillerClip struct {
	Name string  // optional human-readable identifier for structured logs
	PCM  []int16 // 16 kHz mono PCM16 samples
}

// FillerManager holds pre-cached PCM filler clips indexed by language tag
// (e.g. "en-US", "zh-CN") and selects clips round-robin. Safe for concurrent
// use across multiple sessions.
type FillerManager struct {
	mu           sync.Mutex
	byLang       map[string][]FillerClip
	nextIdx      map[string]int
	errorByLang  map[string][]FillerClip
	errorNextIdx map[string]int
}

// NewFillerManager builds a FillerManager from language-keyed clips, copying
// PCM buffers defensively and ignoring empty clips.
func NewFillerManager(clipsByLang map[string][]FillerClip) *FillerManager {
	m := &FillerManager{
		byLang:       make(map[string][]FillerClip, len(clipsByLang)),
		nextIdx:      make(map[string]int, len(clipsByLang)),
		errorByLang:  make(map[string][]FillerClip),
		errorNextIdx: make(map[string]int),
	}
	for lang, clips := range clipsByLang {
		for _, c := range clips {
			m.Add(lang, c)
		}
	}
	return m
}

// LoadFillerDir loads 16 kHz mono WAV filler clips from dir into a
// FillerManager. Filenames are mapped to language keys by their prefix before
// the first '_' or '.' (e.g. "zh-CN_check.wav" -> "zh-cn", "default_hmm.wav" -> "default").
func LoadFillerDir(dir string) (*FillerManager, error) {
	entries, err := os.ReadDir(dir)
	if err != nil {
		return nil, err
	}
	names := make([]string, 0, len(entries))
	for _, e := range entries {
		if !e.IsDir() && strings.EqualFold(filepath.Ext(e.Name()), ".wav") {
			names = append(names, e.Name())
		}
	}
	sort.Strings(names)
	m := NewFillerManager(nil)
	for _, name := range names {
		pcm, err := audio.LoadWAV16k(filepath.Join(dir, name))
		if err != nil {
			return nil, err
		}
		isErr, lang, stem := parseFillerFilename(name)
		clip := FillerClip{Name: stem, PCM: pcm}
		if isErr {
			m.AddError(lang, clip)
		} else {
			m.Add(lang, clip)
		}
	}
	return m, nil
}

// parseFillerFilename extracts whether a WAV file is an error fallback clip
// ("error_<lang>.wav" or "error_<lang>_<label>.wav") and its language prefix.
func parseFillerFilename(name string) (isError bool, lang, stem string) {
	stem = strings.TrimSuffix(name, filepath.Ext(name))
	if strings.HasPrefix(strings.ToLower(stem), "error_") {
		rest := stem[len("error_"):]
		if rest == "" {
			return true, "default", stem
		}
		if idx := strings.IndexByte(rest, '_'); idx > 0 {
			return true, rest[:idx], stem
		}
		return true, rest, stem
	}
	if idx := strings.IndexByte(stem, '_'); idx > 0 {
		return false, stem[:idx], stem
	}
	return false, stem, stem
}

// Add registers a pre-synthesized PCM16 filler clip for lang (e.g. "en-US",
// "zh-CN"). Empty PCM clips are ignored.
func (m *FillerManager) Add(lang string, clip FillerClip) {
	if m == nil || len(clip.PCM) == 0 {
		return
	}
	key := normalizeFillerLang(lang)
	cp := FillerClip{
		Name: clip.Name,
		PCM:  append([]int16(nil), clip.PCM...),
	}
	m.mu.Lock()
	if m.byLang == nil {
		m.byLang = make(map[string][]FillerClip)
		m.nextIdx = make(map[string]int)
	}
	m.byLang[key] = append(m.byLang[key], cp)
	m.mu.Unlock()
}

// Pick returns the next pre-cached filler clip for lang (cycling round-robin).
// Lookup order: exact normalized tag (e.g. "en-us") -> primary subtag match
// (e.g. "en" or any "en-*" bucket) -> "default" -> "en-us" (when lang is empty
// or "multi").
func (m *FillerManager) Pick(lang string) (FillerClip, bool) {
	if m == nil {
		return FillerClip{}, false
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	key, ok := m.resolveKeyLocked(lang)
	if !ok {
		return FillerClip{}, false
	}
	clips := m.byLang[key]
	idx := m.nextIdx[key] % len(clips)
	m.nextIdx[key] = idx + 1
	return clips[idx], true
}

// AddError registers a pre-synthesized PCM16 error/retry prompt clip for lang
// (played when TTS/LLM fails before audio reaches the caller). Empty clips are ignored.
func (m *FillerManager) AddError(lang string, clip FillerClip) {
	if m == nil || len(clip.PCM) == 0 {
		return
	}
	key := normalizeFillerLang(lang)
	cp := FillerClip{
		Name: clip.Name,
		PCM:  append([]int16(nil), clip.PCM...),
	}
	m.mu.Lock()
	if m.errorByLang == nil {
		m.errorByLang = make(map[string][]FillerClip)
		m.errorNextIdx = make(map[string]int)
	}
	m.errorByLang[key] = append(m.errorByLang[key], cp)
	m.mu.Unlock()
}

// PickError returns the next pre-cached error/retry prompt clip for lang.
func (m *FillerManager) PickError(lang string) (FillerClip, bool) {
	if m == nil {
		return FillerClip{}, false
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	key, ok := resolveKeyFromMap(m.errorByLang, lang)
	if !ok {
		return FillerClip{}, false
	}
	clips := m.errorByLang[key]
	idx := m.errorNextIdx[key] % len(clips)
	m.errorNextIdx[key] = idx + 1
	return clips[idx], true
}

// HasClips reports whether at least one clip can be resolved for lang.
func (m *FillerManager) HasClips(lang string) bool {
	if m == nil {
		return false
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	_, ok := m.resolveKeyLocked(lang)
	return ok
}

// Len returns the total number of registered filler clips across all languages.
func (m *FillerManager) Len() int {
	if m == nil {
		return 0
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	total := 0
	for _, clips := range m.byLang {
		total += len(clips)
	}
	return total
}

func (m *FillerManager) resolveKeyLocked(lang string) (string, bool) {
	return resolveKeyFromMap(m.byLang, lang)
}

func resolveKeyFromMap(byLang map[string][]FillerClip, lang string) (string, bool) {
	if len(byLang) == 0 {
		return "", false
	}
	trimmed := strings.ToLower(strings.TrimSpace(lang))
	norm := strings.ReplaceAll(trimmed, "_", "-")
	if norm != "" && norm != "multi" {
		if len(byLang[norm]) > 0 {
			return norm, true
		}
		base := primaryLangSubtag(norm)
		if len(byLang[base]) > 0 {
			return base, true
		}
		// Match e.g. "en" against "en-us" or "zh" against "zh-cn".
		prefix := base + "-"
		for k, clips := range byLang {
			if len(clips) > 0 && strings.HasPrefix(k, prefix) {
				return k, true
			}
		}
	}
	if len(byLang["default"]) > 0 {
		return "default", true
	}
	return "", false
}

func normalizeFillerLang(lang string) string {
	s := strings.ToLower(strings.TrimSpace(lang))
	s = strings.ReplaceAll(s, "_", "-")
	if s == "" {
		return "default"
	}
	return s
}

func primaryLangSubtag(norm string) string {
	if idx := strings.IndexByte(norm, '-'); idx > 0 {
		return norm[:idx]
	}
	return norm
}

func (s *Session) stopFillerTimerLocked() {
	if s.fillerTimer != nil {
		s.fillerTimer.Stop()
		s.fillerTimer = nil
	}
}

func (s *Session) armFillerTimerLocked(gen uint64) {
	s.stopFillerTimerLocked()
	if s.d.Fillers == nil || s.d.FillerDelayMs <= 0 || s.d.STTS == nil || s.d.Out == nil {
		return
	}
	delay := time.Duration(s.d.FillerDelayMs) * time.Millisecond
	s.fillerTimer = s.d.Clock.AfterFunc(delay, func() { s.onFillerTimer(gen) })
}

func (s *Session) onFillerTimer(gen uint64) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.closed || !s.id.AcceptAgent(gen) {
		return
	}
	s.fillerTimer = nil
	// Only splice a filler if no TTS audio has arrived and playback has not started.
	if s.firstFrame || s.ttsAudioSeen || len(s.pcm) > 0 || s.m.State() != state.Thinking {
		return
	}
	lang := s.effectiveLanguageLocked()
	clip, ok := s.d.Fillers.Pick(lang)
	if !ok || len(clip.PCM) == 0 {
		return
	}
	s.pcm = append(s.pcm, clip.PCM...)
	s.fillerPlayed = true
	if s.genLog != nil {
		s.genLog.LogAttrs(s.genCtx, slog.LevelInfo, "filler_played",
			slog.String("clip", clip.Name),
			slog.String("language", lang),
			slog.Int("delay_ms", s.d.FillerDelayMs),
			slog.Int("samples", len(clip.PCM)),
			slog.Float64("duration_ms", round1(clock.SamplesToMs(int64(len(clip.PCM))))),
			slog.Float64("ttfa_ms", 0.0),
		)
	}
}
