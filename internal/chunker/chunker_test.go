package chunker

import (
	"reflect"
	"strings"
	"testing"
)

// feedAll feeds text in rune-sized deltas (worst case for boundary detection)
// and returns every emitted chunk including the final flush.
func feedAll(text string, step int) []string {
	var c Chunker
	var out []string
	for i := 0; i < len(text); i += step {
		j := i + step
		if j > len(text) {
			j = len(text)
		}
		out = append(out, c.Feed(text[i:j])...)
	}
	if r := c.Flush(); r != "" {
		out = append(out, r)
	}
	return out
}

func TestSentencesSplitRegardlessOfDeltaSize(t *testing.T) {
	text := "Sure, I can help with that. Your order ships tomorrow! Anything else?"
	want := []string{"Sure, I can help with that.", "Your order ships tomorrow!", "Anything else?"}
	for _, step := range []int{1, 3, 7, 100} {
		if got := feedAll(text, step); !reflect.DeepEqual(got, want) {
			t.Fatalf("step %d: got %q want %q", step, got, want)
		}
	}
}

func TestDecimalsAndNoTrailingSpaceDoNotSplit(t *testing.T) {
	got := feedAll("The total is 3.5 dollars today.", 2)
	if !reflect.DeepEqual(got, []string{"The total is 3.5 dollars today."}) {
		t.Fatalf("got %q", got)
	}
}

func TestFirstChunkBreaksAtClauseThenOnlySentences(t *testing.T) {
	var c Chunker
	got := c.Feed("Well, if you really want to know the answer, it depends on several things. ")
	// First chunk can break at the comma once it is long enough (28+ chars).
	if len(got) < 1 || !strings.HasPrefix(got[0], "Well, if you really want to know the answer,") {
		t.Fatalf("first chunk = %q", got)
	}
	// After the first chunk, commas no longer split.
	got2 := c.Feed("Then again, it might not, honestly. Done.")
	for _, g := range got2 {
		if strings.HasSuffix(g, ",") {
			t.Fatalf("split at a comma after first chunk: %q", got2)
		}
	}
}

func TestLongRunOnForcesFlush(t *testing.T) {
	text := strings.Repeat("word ", 60) // 300 chars, no punctuation
	got := feedAll(text, 5)
	if len(got) < 2 {
		t.Fatalf("no forced flush: %q", got)
	}
	if strings.Join(got, " ") != strings.TrimSpace(text) {
		t.Fatal("text lost or altered")
	}
}

func TestNewlineFlushesAndFlushReturnsRemainder(t *testing.T) {
	var c Chunker
	if got := c.Feed("First line\nsecond"); !reflect.DeepEqual(got, []string{"First line"}) {
		t.Fatalf("got %q", got)
	}
	if r := c.Flush(); r != "second" {
		t.Fatalf("flush = %q", r)
	}
	if r := c.Flush(); r != "" {
		t.Fatalf("second flush = %q", r)
	}
}

func TestNoTextIsEverLost(t *testing.T) {
	text := "Hi. It's 10.30 now, e.g. late; okay? Yes! Totally fine, I think so, really, truly, deeply."
	for _, step := range []int{1, 2, 5} {
		got := strings.Join(feedAll(text, step), " ")
		if strings.Join(strings.Fields(got), " ") != strings.Join(strings.Fields(text), " ") {
			t.Fatalf("step %d lost text:\n got %q\nwant %q", step, got, text)
		}
	}
}

func TestMultilingualPunctuationSplits(t *testing.T) {
	zh := feedAll("好的没问题。今天天气不错！需要我帮什么忙？", 3)
	wantZh := []string{"好的没问题。", "今天天气不错！", "需要我帮什么忙？"}
	if !reflect.DeepEqual(zh, wantZh) {
		t.Fatalf("zh = %q, want %q", zh, wantZh)
	}
	ja := feedAll("はい、日本語も話せます。どうしましたか？", 3)
	wantJa := []string{"はい、日本語も話せます。", "どうしましたか？"}
	if !reflect.DeepEqual(ja, wantJa) {
		t.Fatalf("ja = %q, want %q", ja, wantJa)
	}
	fa := feedAll("سلام! چطور می\u200cتونم کمکتون کنم؟", 4)
	wantFa := []string{"سلام! چطور می\u200cتونم کمکتون کنم؟"}
	if !reflect.DeepEqual(fa, wantFa) {
		t.Fatalf("fa = %q, want %q", fa, wantFa)
	}
}

func TestFirstChunkFlushesEarlyByWordCountWithoutPunctuation(t *testing.T) {
	var c Chunker
	got := c.Feed("One two three four five six seven eight nine ten ")
	if len(got) < 1 {
		t.Fatal("expected early flush for first chunk after 8 words")
	}
	if got[0] != "One two three four five six seven eight" {
		t.Fatalf("first chunk = %q", got[0])
	}
}
