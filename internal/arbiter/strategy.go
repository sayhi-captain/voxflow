package arbiter

import (
	"errors"
	"fmt"
	"strings"
)

// Endpoint strategy identifiers selected via configuration.
const (
	StrategyFixed          = "fixed"           // Phase 0 baseline: constant silence window
	StrategyDynamicLexical = "dynamic_lexical" // Phase 0+: local lexical hesitation/terminal rules
	StrategySmartTurn      = "smart_turn"      // Phase 1: Smart Turn EOU model via inference worker (placeholder)
)

// ErrModelNotImplemented is returned when a planned Phase 1+ ML endpointing
// strategy is selected before its inference worker client is wired in.
var ErrModelNotImplemented = errors.New("arbiter: model strategy not yet implemented")

// TurnKind classifies the conversational completeness of an utterance.
type TurnKind uint8

const (
	TurnNeutral    TurnKind = iota // standard utterance -> baseline silence window
	TurnHesitation                 // short hesitation / incomplete -> extended silence window
	TurnTerminal                   // greeting / farewell / complete -> tightened silence window
)

// TurnClassifier is the Strategy seam for turn-completeness / EOU recognition.
// Local lexical rules implement it today; Phase 1 plugs in Smart Turn
// (proto voice.infer.v1.Inference/PredictTurn) behind the same interface.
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
// terminal phrase lists.
type LexicalClassifier struct {
	hesitation map[string]struct{}
	terminal   map[string]struct{}
	farewells  []string // suffix-matched farewells (e.g. "okay bye bye")
	maxWords   int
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
	for _, w := range hesWords {
		if n := normalizeText(w); n != "" {
			hes[n] = struct{}{}
		}
	}
	term := make(map[string]struct{}, len(termPhrases))
	var farewells []string
	for _, p := range termPhrases {
		if n := normalizeText(p); n != "" {
			term[n] = struct{}{}
			if isFarewellSuffix(n) {
				farewells = append(farewells, n)
			}
		}
	}
	return &LexicalClassifier{
		hesitation: hes,
		terminal:   term,
		farewells:  farewells,
		maxWords:   maxWords,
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

// Classify implements TurnClassifier.
func (c *LexicalClassifier) Classify(text string) (TurnKind, float64) {
	norm := normalizeText(text)
	if norm == "" {
		return TurnNeutral, 0
	}
	if _, ok := c.terminal[norm]; ok {
		return TurnTerminal, 1.0
	}
	for _, suf := range c.farewells {
		if strings.HasSuffix(norm, " "+suf) {
			return TurnTerminal, 0.9
		}
	}
	words := strings.Fields(norm)
	if len(words) > 0 && len(words) <= c.maxWords {
		allHes := true
		for _, w := range words {
			if _, ok := c.hesitation[w]; !ok {
				allHes = false
				break
			}
		}
		if allHes {
			return TurnHesitation, 0.9
		}
	}
	return TurnNeutral, 0
}

// SmartTurnClassifier is the Phase 1 placeholder strategy for the Smart Turn
// EOU model served over unix:///run/voice/infer.sock (PredictTurn RPC).
type SmartTurnClassifier struct{}

var _ TurnClassifier = (*SmartTurnClassifier)(nil)

// Classify implements TurnClassifier (placeholder until Phase 1 worker wiring).
func (*SmartTurnClassifier) Classify(string) (TurnKind, float64) {
	// TODO(phase1): invoke voice.infer.v1.Inference/PredictTurn and map eou_prob
	// against p_hi / p_lo thresholds to TurnTerminal / TurnHesitation / TurnNeutral.
	return TurnNeutral, 0
}

// EndpointConfig selects and parameterizes an Endpoint strategy.
type EndpointConfig struct {
	Strategy          string
	BaseSamples       int64
	HesitationSamples int64
	TerminalSamples   int64
	Lexical           LexicalConfig
}

// NewEndpoint constructs an Endpoint policy from cfg using the Strategy pattern.
func NewEndpoint(cfg EndpointConfig) (Endpoint, error) {
	switch strings.ToLower(strings.TrimSpace(cfg.Strategy)) {
	case StrategyFixed:
		return NewFixed(cfg.BaseSamples), nil
	case "", StrategyDynamicLexical:
		clf := NewLexicalClassifier(cfg.Lexical)
		return NewDynamicWithClassifier(cfg.BaseSamples, cfg.HesitationSamples, cfg.TerminalSamples, clf), nil
	case StrategySmartTurn:
		return nil, fmt.Errorf("%w: %s (planned for Phase 1 Smart Turn PredictTurn worker)", ErrModelNotImplemented, StrategySmartTurn)
	default:
		return nil, fmt.Errorf("arbiter: unknown endpoint strategy %q", cfg.Strategy)
	}
}
