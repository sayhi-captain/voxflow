// Package chunker splits streamed LLM text into speakable chunks for
// streaming TTS: it flushes at sentence ends (and, for the very first chunk,
// at an earlier clause break or word threshold) so speech can start before the
// reply is done.
package chunker

import (
	"strings"
	"unicode/utf8"

	"github.com/sayhi-captain/voxflow/internal/lang"
)

// Default sentence and first-chunk splitting thresholds.
const (
	DefaultMinSentence        = 8   // minimum runes for ASCII sentence split (avoids "No." splits mid-thought)
	DefaultMinSentenceCJK     = 3   // CJK/full-width sentences are compact (e.g. "好的。")
	DefaultFirstClause        = 18  // first chunk may break at ASCII , ; : once this many runes long
	DefaultFirstClauseCJK     = 8   // first chunk may break at CJK/Arabic clause punctuation once this many runes long
	DefaultFirstChunkMaxWords = 8   // first chunk without punctuation flushes at space after this many words
	DefaultFirstChunkMinRunes = 36  // minimum runes before word-count first-chunk flush fires
	DefaultMaxUnflushed       = 160 // force a flush once the buffer reaches this many runes
)

// Config tunes sentence and first-chunk splitting thresholds. Zero fields use
// their Default* values.
type Config struct {
	MinSentence        int
	MinSentenceCJK     int
	FirstClause        int
	FirstClauseCJK     int
	FirstChunkMaxWords int
	FirstChunkMinRunes int
	MaxUnflushed       int
}

// DefaultConfig returns the default chunking thresholds.
func DefaultConfig() Config {
	return Config{
		MinSentence:        DefaultMinSentence,
		MinSentenceCJK:     DefaultMinSentenceCJK,
		FirstClause:        DefaultFirstClause,
		FirstClauseCJK:     DefaultFirstClauseCJK,
		FirstChunkMaxWords: DefaultFirstChunkMaxWords,
		FirstChunkMinRunes: DefaultFirstChunkMinRunes,
		MaxUnflushed:       DefaultMaxUnflushed,
	}
}

func (cfg Config) withDefaults() Config {
	d := DefaultConfig()
	if cfg.MinSentence <= 0 {
		cfg.MinSentence = d.MinSentence
	}
	if cfg.MinSentenceCJK <= 0 {
		cfg.MinSentenceCJK = d.MinSentenceCJK
	}
	if cfg.FirstClause <= 0 {
		cfg.FirstClause = d.FirstClause
	}
	if cfg.FirstClauseCJK <= 0 {
		cfg.FirstClauseCJK = d.FirstClauseCJK
	}
	if cfg.FirstChunkMaxWords <= 0 {
		cfg.FirstChunkMaxWords = d.FirstChunkMaxWords
	}
	if cfg.FirstChunkMinRunes <= 0 {
		cfg.FirstChunkMinRunes = d.FirstChunkMinRunes
	}
	if cfg.MaxUnflushed <= 0 {
		cfg.MaxUnflushed = d.MaxUnflushed
	}
	return cfg
}

// Chunker accumulates deltas and emits chunks. The zero value is ready and
// uses DefaultConfig.
type Chunker struct {
	cfg  Config
	buf  strings.Builder
	sent bool // has any chunk been emitted yet
}

// New constructs a Chunker with cfg (zero fields fall back to defaults).
func New(cfg Config) Chunker {
	return Chunker{cfg: cfg.withDefaults()}
}

func (c *Chunker) limits() Config {
	if c.cfg.MaxUnflushed == 0 {
		return DefaultConfig()
	}
	return c.cfg
}

// Feed appends a delta and returns any chunks that are now complete. Chunks
// keep their trailing space/punctuation stripped of leading whitespace.
func (c *Chunker) Feed(delta string) []string {
	c.buf.WriteString(delta)
	var out []string
	for {
		s := c.buf.String()
		i := c.boundary(s)
		if i < 0 {
			return out
		}
		chunk := strings.TrimSpace(s[:i])
		rest := s[i:]
		c.buf.Reset()
		c.buf.WriteString(strings.TrimLeft(rest, " \t"))
		if chunk != "" {
			out = append(out, chunk)
			c.sent = true
		}
	}
}

// Flush returns whatever text remains (possibly empty) and resets the buffer.
func (c *Chunker) Flush() string {
	s := strings.TrimSpace(c.buf.String())
	c.buf.Reset()
	if s != "" {
		c.sent = true
	}
	return s
}

// boundary returns the byte index just after the last character of the first
// flushable chunk in s, or -1.
func (c *Chunker) boundary(s string) int {
	lim := c.limits()
	runes := 0
	words := 0
	inWord := false
	wordFallback := -1
	for i := 0; i < len(s); {
		r, w := utf8.DecodeRuneInString(s[i:])
		runes++
		next := i + w
		if r == ' ' || r == '\t' || r == '\n' {
			if inWord {
				words++
				inWord = false
			}
		} else {
			inWord = true
		}
		switch r {
		case '\n':
			if strings.TrimSpace(s[:i]) != "" {
				return next
			}
		case '.', '!', '?':
			// Sentence end only when followed by whitespace (so "3.5" and
			// "e.g." mid-token do not split) and long enough.
			if next < len(s) && (s[next] == ' ' || s[next] == '\n') && runes >= lim.MinSentence && !digitDot(s, i) {
				return next
			}
		case '。', '！', '？', '؟', '।', '॥', '።', '፧', '፨':
			// Universal non-ASCII sentence terminators (CJK, Arabic/Persian,
			// Devanagari/Indic, Ethiopic) do not require a trailing space.
			if runes >= lim.MinSentenceCJK {
				return next
			}
		case ',', ';', ':':
			if !c.sent && runes >= lim.FirstClause && next < len(s) && s[next] == ' ' {
				return next
			}
		case '，', '、', '；', '：', '،', '؛':
			if !c.sent && runes >= lim.FirstClauseCJK {
				return next
			}
		case ' ':
			if !c.sent && wordFallback < 0 && words >= lim.FirstChunkMaxWords && runes >= lim.FirstChunkMinRunes {
				wordFallback = next
			}
			if runes >= lim.MaxUnflushed {
				return next
			}
		default:
			// For compact/non-space-delimited scripts (Han, Kana, Hangul, Thai,
			// Lao, Myanmar, Khmer), force a flush at maxUnflushed even without spaces.
			if runes >= lim.MaxUnflushed && lang.IsCompactScript(r) {
				return next
			}
		}
		i = next
	}
	return wordFallback
}

// digitDot reports whether s[i] is a '.' between digits ("3.5", "10.30").
func digitDot(s string, i int) bool {
	return s[i] == '.' && i > 0 && i+1 < len(s) && s[i-1] >= '0' && s[i-1] <= '9' && s[i+1] >= '0' && s[i+1] <= '9'
}
