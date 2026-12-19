package arbiter

import (
	"fmt"
	"strings"
	"unicode"
)

// Endpoint strategy identifiers selected via configuration.
const (
	StrategyFixed          = "fixed"           // Phase 0 baseline: constant silence window
	StrategyDynamicLexical = "dynamic_lexical" // Phase 0+: local lexical hesitation/terminal rules
	StrategyDynamicProb    = "dynamic_prob"    // Phase 1: asynchronous EOU probability W(p) via ProbAware
)

// TurnKind classifies the conversational completeness of an utterance.
type TurnKind uint8

const (
	TurnNeutral    TurnKind = iota // standard utterance -> baseline silence window
	TurnHesitation                 // short hesitation / incomplete -> extended silence window
	TurnTerminal                   // greeting / farewell / complete -> tightened silence window
)

// String returns the canonical lowercase label for telemetry.
func (k TurnKind) String() string {
	switch k {
	case TurnHesitation:
		return "hesitation"
	case TurnTerminal:
		return "terminal"
	default:
		return "neutral"
	}
}

// TurnClassifier is the Strategy seam for local rule-based turn-completeness
// classification used by Dynamic (dynamic_lexical).
type TurnClassifier interface {
	Classify(text string) (kind TurnKind, confidence float64)
}

// LexicalConfig configures the local rule-based TurnClassifier.
type LexicalConfig struct {
	HesitationWords    []string
	TerminalPhrases    []string
	HesitationMaxWords int
}

// DefaultHesitationWords returns a fresh copy of the built-in hesitation words.
func DefaultHesitationWords() []string {
	return []string{
		"yeah", "yes", "okay", "ok", "well", "so",
		"um", "uh", "uhh", "umm", "hmm", "hm",
		"erm", "like", "right", "wait", "actually",
		"and", "but", "or",
		"嗯", "呃", "那个", "就是", "然后",
	}
}

// DefaultTerminalPhrases returns a fresh copy of the built-in terminal phrases.
func DefaultTerminalPhrases() []string {
	return []string{
		"bye", "bye bye", "goodbye", "good bye", "see you",
		"thanks", "thank you",
		"拜拜", "再见", "谢谢",
	}
}

// LexicalClassifier classifies turns using configurable local hesitation and
// terminal phrase lists, with CJK-aware tokenization for Chinese utterances
// that contain no whitespace between words.
type LexicalClassifier struct {
	hesitation    map[string]struct{}
	cjkHesitation []string // CJK hesitation entries for substring DP matching
	terminal      map[string]struct{}
	farewells     []string // suffix-matched farewells (e.g. "okay bye bye", "好的再见")
	maxWords      int
}

var _ TurnClassifier = (*LexicalClassifier)(nil)

// NewLexicalClassifier builds a LexicalClassifier from cfg, falling back to
// built-in word lists when slices are empty.
func NewLexicalClassifier(cfg LexicalConfig) *LexicalClassifier {
	hesWords := cfg.HesitationWords
	if len(hesWords) == 0 {
		hesWords = DefaultHesitationWords()
	}
	termPhrases := cfg.TerminalPhrases
	if len(termPhrases) == 0 {
		termPhrases = DefaultTerminalPhrases()
	}
	maxWords := cfg.HesitationMaxWords
	if maxWords <= 0 {
		maxWords = 2
	}
	hes := make(map[string]struct{}, len(hesWords))
	var cjkHes []string
	for _, w := range hesWords {
		if n := normalizeText(w); n != "" {
			if _, seen := hes[n]; !seen {
				hes[n] = struct{}{}
				if containsCJK(n) {
					cjkHes = append(cjkHes, n)
				}
			}
		}
	}
	term := make(map[string]struct{}, len(termPhrases))
	var farewells []string
	for _, p := range termPhrases {
		if n := normalizeText(p); n != "" {
			if _, seen := term[n]; !seen {
				term[n] = struct{}{}
				if isFarewellSuffix(n) {
					farewells = append(farewells, n)
				}
			}
		}
	}
	return &LexicalClassifier{
		hesitation:    hes,
		cjkHesitation: cjkHes,
		terminal:      term,
		farewells:     farewells,
		maxWords:      maxWords,
	}
}

func isFarewellSuffix(norm string) bool {
	switch norm {
	case "bye", "bye bye", "goodbye", "good bye", "see you", "拜拜", "再见":
		return true
	default:
		return false
	}
}

func isCJK(r rune) bool {
	return unicode.Is(unicode.Han, r)
}

func containsCJK(s string) bool {
	for _, r := range s {
		if isCJK(r) {
			return true
		}
	}
	return false
}

// Classify implements TurnClassifier.
func (c *LexicalClassifier) Classify(text string) (TurnKind, float64) {
	trimmed := strings.TrimSpace(text)
	norm := normalizeText(trimmed)
	if norm == "" {
		return TurnNeutral, 0
	}
	if _, ok := c.terminal[norm]; ok {
		return TurnTerminal, 1.0
	}
	for _, suf := range c.farewells {
		if containsCJK(suf) {
			if strings.HasSuffix(norm, suf) {
				return TurnTerminal, 0.9
			}
		} else if strings.HasSuffix(norm, " "+suf) {
			return TurnTerminal, 0.9
		}
	}
	if c.isHesitationUtterance(norm) {
		return TurnHesitation, 0.9
	}
	// Explicit question mark on a non-hesitation utterance is a strong terminal
	// cue that audio-only EOU models often score low due to rising intonation.
	if strings.HasSuffix(trimmed, "?") || strings.HasSuffix(trimmed, "？") {
		return TurnTerminal, 0.85
	}
	return TurnNeutral, 0
}

// isHesitationUtterance reports whether norm consists solely of 1..maxWords
// hesitation tokens. Whitespace-delimited fields containing CJK runes are
// segmented at CJK/non-CJK boundaries and matched via minimum-token DP against
// the hesitation lexicon, since Chinese ASR transcripts omit spaces.
func (c *LexicalClassifier) isHesitationUtterance(norm string) bool {
	fields := strings.Fields(norm)
	if len(fields) == 0 || len(fields) > c.maxWords {
		return false
	}
	total := 0
	for _, f := range fields {
		if _, ok := c.hesitation[f]; ok {
			total++
			if total > c.maxWords {
				return false
			}
			continue
		}
		if !containsCJK(f) {
			return false
		}
		n, ok := c.countMixedFieldHesitation(f)
		if !ok {
			return false
		}
		total += n
		if total > c.maxWords {
			return false
		}
	}
	return total > 0 && total <= c.maxWords
}

// countMixedFieldHesitation splits a single non-whitespace field into
// contiguous CJK and non-CJK runs (e.g. "um那个" -> "um", "那个") and counts
// the minimum number of hesitation tokens covering the entire field.
func (c *LexicalClassifier) countMixedFieldHesitation(field string) (int, bool) {
	runes := []rune(field)
	total := 0
	i := 0
	for i < len(runes) {
		cjkRun := isCJK(runes[i])
		j := i + 1
		for j < len(runes) && isCJK(runes[j]) == cjkRun {
			j++
		}
		seg := string(runes[i:j])
		if !cjkRun {
			if _, ok := c.hesitation[seg]; !ok {
				return 0, false
			}
			total++
		} else {
			n, ok := c.minCJKTokens(seg)
			if !ok {
				return 0, false
			}
			total += n
		}
		if total > c.maxWords {
			return 0, false
		}
		i = j
	}
	return total, total > 0
}

// minCJKTokens finds the fewest CJK hesitation lexicon entries that partition s.
func (c *LexicalClassifier) minCJKTokens(s string) (int, bool) {
	if _, ok := c.hesitation[s]; ok {
		return 1, true
	}
	if len(c.cjkHesitation) == 0 {
		return 0, false
	}
	n := len(s)
	const inf = 1 << 30
	dp := make([]int, n+1)
	for i := 1; i <= n; i++ {
		dp[i] = inf
	}
	for i := 0; i < n; i++ {
		if dp[i] >= c.maxWords {
			continue
		}
		rem := s[i:]
		for _, w := range c.cjkHesitation {
			if strings.HasPrefix(rem, w) {
				next := i + len(w)
				if dp[i]+1 < dp[next] {
					dp[next] = dp[i] + 1
				}
			}
		}
	}
	if dp[n] >= inf {
		return 0, false
	}
	return dp[n], true
}

// EndpointConfig selects and parameterizes an Endpoint strategy.
type EndpointConfig struct {
	Strategy          string
	BaseSamples       int64
	HesitationSamples int64
	TerminalSamples   int64
	WMinSamples       int64
	WMaxSamples       int64
	WMaxDigitSamples  int64
	PHi               float64
	PLo               float64
	Lexical           LexicalConfig
	// Classifier optionally overrides the default LexicalClassifier seam so
	// local or remote model-based classifiers can plug in without modifying
	// endpoint policies.
	Classifier TurnClassifier
}

// NewEndpoint constructs an Endpoint policy from cfg using the Strategy pattern.
func NewEndpoint(cfg EndpointConfig) (Endpoint, error) {
	clf := cfg.Classifier
	switch strings.ToLower(strings.TrimSpace(cfg.Strategy)) {
	case StrategyFixed:
		return NewFixed(cfg.BaseSamples), nil
	case "", StrategyDynamicLexical:
		if clf == nil {
			clf = NewLexicalClassifier(cfg.Lexical)
		}
		return NewDynamicWithClassifier(cfg.BaseSamples, cfg.HesitationSamples, cfg.TerminalSamples, clf), nil
	case StrategyDynamicProb:
		if clf == nil && cfg.TerminalSamples > 0 {
			clf = NewLexicalClassifier(cfg.Lexical)
		}
		return NewDynamicProb(DynamicProbConfig{
			FallbackSamples:  cfg.BaseSamples,
			WMinSamples:      cfg.WMinSamples,
			WMaxSamples:      cfg.WMaxSamples,
			WMaxDigitSamples: cfg.WMaxDigitSamples,
			TerminalSamples:  cfg.TerminalSamples,
			PHi:              cfg.PHi,
			PLo:              cfg.PLo,
			Classifier:       clf,
		}), nil
	default:
		return nil, fmt.Errorf("arbiter: unknown endpoint strategy %q", cfg.Strategy)
	}
}
