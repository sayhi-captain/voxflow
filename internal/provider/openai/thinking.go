package openai

import (
	"net/url"
	"strings"
	"sync"
)

// Dialect represents the upstream LLM provider/gateway protocol dialect,
// completely decoupled from specific model names.
type Dialect string

// Supported upstream LLM protocol dialects.
const (
	DialectThinkingObj   Dialect = "thinking_obj" // DeepSeek, Volcengine Ark, BytePlus, Zhipu, Moonshot
	DialectDashScope     Dialect = "dashscope"    // Alibaba Cloud DashScope / Bailian
	DialectOpenRouter    Dialect = "openrouter"   // OpenRouter
	DialectOpenAI        Dialect = "openai"       // OpenAI, Gemini OAI-compat, LiteLLM, Generic
	DialectStrictLowOnly Dialect = "strict_low"   // Groq, Cerebras (rejects "none" & unknown fields)
	DialectSelfHosted    Dialect = "self_hosted"  // vLLM, SGLang
	DialectNone          Dialect = "none"         // Passthrough without injection
)

// FallbackLevel represents the runtime thinking-parameter backoff ladder for an
// upstream endpoint.
type FallbackLevel uint8

// Thinking-parameter fallback levels.
const (
	FallbackDisable FallbackLevel = iota // Preferred: explicitly disable thinking
	FallbackMinimal                      // Backoff 1: some endpoints reject "none"; fall back to minimal
	FallbackOmit                         // Backoff 2: omit all thinking parameters to keep requests working
)

// ThinkingOption follows the Uber Go Style Guide interface-based functional
// options pattern so options are comparable and easy to test.
type ThinkingOption interface {
	apply(*thinkingCtrlConfig)
}

type thinkingCtrlConfig struct {
	provider  string
	baseURL   string
	extraBody map[string]any
}

type providerOption string

func (o providerOption) apply(c *thinkingCtrlConfig) { c.provider = string(o) }

// WithProvider explicitly specifies the upstream provider (takes precedence
// over BaseURL host inference).
func WithProvider(provider string) ThinkingOption { return providerOption(provider) }

type baseURLOption string

func (o baseURLOption) apply(c *thinkingCtrlConfig) { c.baseURL = string(o) }

// WithBaseURL specifies the upstream BaseURL used to infer the provider dialect
// when no explicit provider is configured.
func WithBaseURL(rawURL string) ThinkingOption { return baseURLOption(rawURL) }

type extraBodyOption map[string]any

func (o extraBodyOption) apply(c *thinkingCtrlConfig) {
	if len(o) == 0 {
		return
	}
	// Copy map at the boundary to prevent data races if the caller mutates it later.
	copied := make(map[string]any, len(o))
	for k, v := range o {
		copied[k] = v
	}
	c.extraBody = copied
}

// WithExtraBody provides a configuration-level escape hatch; when non-empty,
// its key-value pairs are merged directly and override the default dialect strategy.
func WithExtraBody(m map[string]any) ThinkingOption { return extraBodyOption(m) }

// ThinkingController injects provider-appropriate parameters to disable
// reasoning/thinking and automatically backs off on HTTP 400 errors.
type ThinkingController struct {
	dialect   Dialect
	extraBody map[string]any

	mu     sync.RWMutex
	levels map[string]FallbackLevel
}

// NewThinkingController creates a ThinkingController configured with opts.
func NewThinkingController(opts ...ThinkingOption) *ThinkingController {
	var cfg thinkingCtrlConfig
	for _, opt := range opts {
		if opt != nil {
			opt.apply(&cfg)
		}
	}
	return &ThinkingController{
		dialect:   resolveDialect(cfg.provider, cfg.baseURL),
		extraBody: cfg.extraBody,
		levels:    make(map[string]FallbackLevel),
	}
}

// Dialect returns the resolved provider protocol dialect.
func (c *ThinkingController) Dialect() Dialect { return c.dialect }

// Apply injects thinking-disable parameters into payload and returns a
// human-readable description of the applied parameter for structured logging.
func (c *ThinkingController) Apply(cacheKey string, payload map[string]any) string {
	if len(c.extraBody) > 0 {
		for k, v := range c.extraBody {
			payload[k] = v
		}
		return "extra_body_override"
	}

	level := c.levelFor(cacheKey)
	if level >= FallbackOmit || c.dialect == DialectNone {
		return "omitted"
	}

	switch c.dialect {
	case DialectThinkingObj:
		if level == FallbackDisable {
			delete(payload, "reasoning_effort")
			payload["thinking"] = map[string]any{"type": "disabled"}
			return "thinking.type=disabled"
		}
	case DialectDashScope:
		if level == FallbackDisable {
			payload["enable_thinking"] = false
			return "enable_thinking=false"
		}
	case DialectOpenRouter:
		if level == FallbackDisable {
			payload["reasoning"] = map[string]any{"enabled": false}
			return "reasoning.enabled=false"
		}
		payload["reasoning"] = map[string]any{"effort": "minimal"}
		return "reasoning.effort=minimal"
	case DialectOpenAI:
		if level == FallbackDisable {
			payload["reasoning_effort"] = "none"
			return "reasoning_effort=none"
		}
		payload["reasoning_effort"] = "minimal"
		return "reasoning_effort=minimal"
	case DialectStrictLowOnly:
		if level == FallbackDisable {
			payload["reasoning_effort"] = "low"
			return "reasoning_effort=low"
		}
	case DialectSelfHosted:
		if level == FallbackDisable {
			payload["chat_template_kwargs"] = map[string]any{"enable_thinking": false}
			return "chat_template_kwargs.enable_thinking=false"
		}
	}
	return "omitted"
}

// RecordBadRequest advances the backoff ladder when the upstream returns HTTP
// 400 referencing a thinking/reasoning parameter. Returns shouldRetry=true when
// the caller should immediately retry with the next level.
func (c *ThinkingController) RecordBadRequest(cacheKey string, errBody string) (next FallbackLevel, shouldRetry bool) {
	if len(c.extraBody) > 0 || !isThinkingParamError(errBody) {
		return FallbackOmit, false
	}

	c.mu.Lock()
	defer c.mu.Unlock()

	cur := c.levels[cacheKey]
	if cur >= FallbackOmit {
		return cur, false
	}

	// Only OpenAI and OpenRouter support a "minimal" intermediate level.
	if cur == FallbackDisable && (c.dialect == DialectOpenAI || c.dialect == DialectOpenRouter) {
		next = FallbackMinimal
	} else {
		next = FallbackOmit
	}
	c.levels[cacheKey] = next
	return next, true
}

func (c *ThinkingController) levelFor(cacheKey string) FallbackLevel {
	c.mu.RLock()
	defer c.mu.RUnlock()
	return c.levels[cacheKey]
}

func resolveDialect(configuredProvider, rawBaseURL string) Dialect {
	switch strings.ToLower(strings.TrimSpace(configuredProvider)) {
	case "deepseek", "volcengine", "ark", "byteplus", "zhipu", "glm", "moonshot", "kimi":
		return DialectThinkingObj
	case "dashscope", "aliyun", "bailian", "qwen":
		return DialectDashScope
	case "openrouter":
		return DialectOpenRouter
	case "openai", "gemini", "google", "litellm", "openai-compatible":
		return DialectOpenAI
	case "groq", "cerebras":
		return DialectStrictLowOnly
	case "vllm", "sglang":
		return DialectSelfHosted
	case "none", "passthrough":
		return DialectNone
	}

	u, err := url.Parse(rawBaseURL)
	if err != nil {
		return DialectOpenAI
	}
	host := strings.ToLower(u.Hostname())
	switch {
	case strings.Contains(host, "deepseek.com"),
		strings.Contains(host, "volces.com"),
		strings.Contains(host, "bytepluses.com"),
		strings.Contains(host, "bigmodel.cn"),
		strings.Contains(host, "moonshot.cn"):
		return DialectThinkingObj
	case strings.Contains(host, "dashscope"):
		return DialectDashScope
	case strings.Contains(host, "openrouter.ai"):
		return DialectOpenRouter
	case strings.Contains(host, "groq.com"),
		strings.Contains(host, "cerebras.ai"):
		return DialectStrictLowOnly
	default:
		return DialectOpenAI
	}
}

func isThinkingParamError(body string) bool {
	lower := strings.ToLower(body)
	for _, kw := range []string{
		"thinking", "reasoning_effort", "enable_thinking",
		"chat_template_kwargs", "unknown field", "unrecognized request argument",
	} {
		if strings.Contains(lower, kw) {
			return true
		}
	}
	return false
}
