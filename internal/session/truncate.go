package session

import (
	"math"
	"strings"
	"unicode"
	"unicode/utf8"

	"github.com/sayhi-captain/voxflow/internal/audio"
	"github.com/sayhi-captain/voxflow/internal/lang"
	"github.com/sayhi-captain/voxflow/internal/provider"
)

func (s *Session) estimatePlayedSamplesLocked(gen uint64, now int64) int64 {
	if s.d.STTS == nil {
		// Mock path has no paced PCM frames: derive elapsed playback from clock.
		if s.firstAudioTs > 0 && now > s.firstAudioTs {
			return now - s.firstAudioTs
		}
		return 0
	}
	if s.ackedGen == gen && s.ackedSamples > 0 {
		if s.sentSamples > 0 && s.ackedSamples > s.sentSamples {
			return s.sentSamples
		}
		return s.ackedSamples
	}
	est := s.sentSamples - s.clientBufSamples
	if est < 0 {
		return 0
	}
	return est
}

// commitTruncatedReplyLocked truncates s.reply using word-level TTS timestamps
// when available (falling back to sample-ratio estimation otherwise), writes
// the spoken prefix to conversation history (skipping < 200 ms), and notifies
// the UI via OnText("agent", ...).
func (s *Session) commitTruncatedReplyLocked(playedSamples int64) string {
	full := strings.TrimSpace(s.reply.String())
	if full == "" || playedSamples < minAudibleTruncateSamples {
		return ""
	}
	var spoken string
	truncatedByTime := false
	if len(s.wordSpans) > 0 {
		playedSec := float64(playedSamples) / float64(audio.SampleRate)
		var words []string
		for _, ws := range s.wordSpans {
			if ws.StartSec <= playedSec {
				words = append(words, ws.Word)
			} else {
				truncatedByTime = true
				break
			}
		}
		if len(words) > 0 {
			spoken = alignSpokenPrefix(full, words)
		}
	}
	var frac float64
	if spoken == "" {
		totalSamples := s.sentSamples + int64(len(s.pcm))
		if !s.ttsDone {
			// Estimate full duration when TTS is still streaming.
			estSamples := estimateTextDurationSamples(full)
			if estSamples > totalSamples {
				totalSamples = estSamples
			}
		}
		if totalSamples <= 0 {
			totalSamples = playedSamples
		}
		frac = float64(playedSamples) / float64(totalSamples)
		if frac > 1 {
			frac = 1
		}
		spoken = truncateTextByFraction(full, frac)
		truncatedByTime = frac < 0.95 && spoken != full
	}
	if spoken == "" {
		return ""
	}
	annotated := spoken
	if truncatedByTime && spoken != full {
		annotated = spoken + "... [interrupted]"
	}
	// Store clean spoken text (without synthetic "... [interrupted]" markers) in
	// LLM conversation history and lastAgentText so autoregressive models never
	// imitate trailing ellipsis cutoffs and EOU text models see natural prose.
	// Keep the annotated string for UI display and telemetry logs only.
	s.lastAgentText = spoken
	s.hist = append(s.hist, provider.Message{Role: "assistant", Content: spoken})
	s.notifyText("agent", annotated)
	return annotated
}

// alignSpokenPrefix maps ordered TTS word/character timestamps back onto full
// so original CJK, Latin, RTL, and code-switched spacing/punctuation are
// preserved without inserting synthetic spaces (e.g. "B u i l d"). Falls back
// to joinSpokenTokens when TTS normalizes text (e.g. numbers to words).
func alignSpokenPrefix(full string, words []string) string {
	pos := 0
	matched := 0
	for _, raw := range words {
		tok := strings.TrimSpace(raw)
		if tok == "" {
			continue
		}
		tokRunes := []rune(tok)
		// First try skipping only whitespace.
		if end, ok := matchTokenAt(full, pos, tokRunes, false); ok {
			pos = end
			matched++
			continue
		}
		// Retry skipping intervening whitespace/punctuation (e.g. TTS omitted quotes/commas).
		if end, ok := matchTokenAt(full, pos, tokRunes, true); ok {
			pos = end
			matched++
			continue
		}
		return joinSpokenTokens(words)
	}
	if matched == 0 || pos <= 0 {
		return ""
	}
	return strings.TrimSpace(full[:pos])
}

func matchTokenAt(full string, pos int, tokRunes []rune, skipPunct bool) (int, bool) {
	i := pos
	for i < len(full) {
		r, sz := utf8.DecodeRuneInString(full[i:])
		if unicode.IsSpace(r) || (skipPunct && (unicode.IsPunct(r) || unicode.IsSymbol(r))) {
			i += sz
			continue
		}
		break
	}
	cur := i
	for _, tr := range tokRunes {
		if cur >= len(full) {
			return 0, false
		}
		fr, sz := utf8.DecodeRuneInString(full[cur:])
		if unicode.ToLower(fr) != unicode.ToLower(tr) {
			return 0, false
		}
		cur += sz
	}
	return cur, true
}

func joinSpokenTokens(words []string) string {
	var b strings.Builder
	var prevLast rune
	hasPrev := false
	for _, raw := range words {
		tok := strings.TrimSpace(raw)
		if tok == "" {
			continue
		}
		first, _ := utf8.DecodeRuneInString(tok)
		if hasPrev {
			needSpace := !lang.IsCompactScript(prevLast) &&
				!lang.IsCompactScript(first) &&
				!unicode.IsPunct(first) &&
				!noTrailingSpacePunct(prevLast)
			if needSpace {
				b.WriteByte(' ')
			}
		}
		b.WriteString(tok)
		prevLast, _ = utf8.DecodeLastRuneInString(tok)
		hasPrev = true
	}
	return strings.TrimSpace(b.String())
}

func noTrailingSpacePunct(r rune) bool {
	if !unicode.IsPunct(r) {
		return false
	}
	return unicode.Is(unicode.Ps, r) || unicode.Is(unicode.Pi, r) || r >= 0x3000
}

func estimateTextDurationSamples(text string) int64 {
	var totalMs float64
	for _, r := range text {
		switch {
		case unicode.IsSpace(r):
			totalMs += 20
		case unicode.Is(unicode.Han, r) || unicode.Is(unicode.Hiragana, r) || unicode.Is(unicode.Katakana, r) || unicode.Is(unicode.Hangul, r):
			totalMs += 190
		default:
			totalMs += 65
		}
	}
	return int64(math.Round(totalMs * float64(audio.SampleRate) / 1000.0))
}

// truncateTextByFraction cuts text near frac without splitting ASCII words in half.
func truncateTextByFraction(text string, frac float64) string {
	if frac >= 0.98 {
		return text
	}
	runes := []rune(text)
	if len(runes) == 0 {
		return ""
	}
	cut := int(math.Round(float64(len(runes)) * frac))
	if cut <= 0 {
		cut = 1
	}
	if cut >= len(runes) {
		return text
	}
	// If cutting inside an ASCII word, snap back to the preceding whitespace boundary.
	if runes[cut] < 128 && unicode.IsLetter(runes[cut]) && runes[cut-1] < 128 && unicode.IsLetter(runes[cut-1]) {
		back := cut
		for back > 0 && !unicode.IsSpace(runes[back-1]) {
			back--
		}
		if back > 0 {
			cut = back
		}
	}
	return strings.TrimSpace(string(runes[:cut]))
}
