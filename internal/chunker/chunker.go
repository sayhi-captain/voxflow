// Package chunker splits streamed LLM text into speakable chunks for
// streaming TTS: it flushes at sentence ends (and, for the very first chunk,
// at an earlier clause break) so speech can start before the reply is done.
package chunker

import "strings"

const (
	minSentence  = 8   // never flush a sentence shorter than this (avoids "No." splits mid-thought)
	firstClause  = 28  // first chunk may break at , ; : once this long
	maxUnflushed = 160 // force a flush at a space once the buffer is this long
)

// Chunker accumulates deltas and emits chunks. The zero value is ready.
type Chunker struct {
	buf  strings.Builder
	sent bool // has any chunk been emitted yet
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

// boundary returns the index just after the last character of the first
// flushable chunk in s, or -1.
func (c *Chunker) boundary(s string) int {
	for i := 0; i < len(s); i++ {
		switch s[i] {
		case '\n':
			if strings.TrimSpace(s[:i]) != "" {
				return i + 1
			}
		case '.', '!', '?':
			// Sentence end only when followed by whitespace (so "3.5" and
			// "e.g." mid-token do not split) and long enough.
			if i+1 < len(s) && (s[i+1] == ' ' || s[i+1] == '\n') && i+1 >= minSentence && !digitDot(s, i) {
				return i + 1
			}
		case ',', ';', ':':
			if !c.sent && i+1 >= firstClause && i+1 < len(s) && s[i+1] == ' ' {
				return i + 1
			}
		case ' ':
			if i >= maxUnflushed {
				return i + 1
			}
		}
	}
	return -1
}

// digitDot reports whether s[i] is a '.' between digits ("3.5", "10.30").
func digitDot(s string, i int) bool {
	return s[i] == '.' && i > 0 && i+1 < len(s) && s[i-1] >= '0' && s[i-1] <= '9' && s[i+1] >= '0' && s[i+1] <= '9'
}
