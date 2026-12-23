package openai

import "github.com/sayhi-captain/voxflow/internal/provider"

// LLMModels declares capability metadata for common OpenAI-compatible chat
// completion models. Because users frequently point OPENAI_BASE_URL at
// third-party gateways (DeepSeek, DashScope, Groq, OpenRouter, vLLM), Model
// remains explicitly configured via OPENAI_MODEL rather than auto-selected.
var LLMModels = []provider.ModelCap{
	{
		Model:       "gpt-4o-mini",
		Family:      "gpt-4o",
		Endpoint:    DefaultBaseURL,
		Languages:   []string{"*"},
		CostPerUnit: 0.00015, // indicative input USD per 1k tokens
		Priority:    0,
	},
	{
		Model:       "gpt-4o",
		Family:      "gpt-4o",
		Endpoint:    DefaultBaseURL,
		Languages:   []string{"*"},
		CostPerUnit: 0.0025,
		Priority:    1,
	},
}
