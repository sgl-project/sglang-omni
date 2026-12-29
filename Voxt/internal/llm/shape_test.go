package llm

import (
	"reflect"
	"testing"
)

// TestShape: a program that makes its own requests gets what each service needs,
// and not what the user set for the length and form of Voxt's answers.
func TestShape(t *testing.T) {
	temperature, most := 0.5, 100
	for name, tc := range map[string]struct {
		id, model string
		g         Generation
		field     string
		patch     map[string]any
	}{
		"openai":             {id: "openai", model: "gpt-5.2", field: "max_completion_tokens", patch: map[string]any{"temperature": nil}},
		"openai's older":     {id: "openai", model: "gpt-4.1", field: "max_completion_tokens", patch: map[string]any{}},
		"thinking off":       {id: "deepseek", model: "deepseek-v4-pro", field: "max_tokens", patch: map[string]any{"thinking": map[string]any{"type": "disabled"}}},
		"claude that thinks": {id: "anthropic", model: "claude-opus-5-5", field: "max_tokens", patch: map[string]any{}},
		"claude 5.6":         {id: "anthropic", model: "claude-sonnet-5-6", field: "max_tokens", patch: map[string]any{}},
		"claude budget":      {id: "anthropic", model: "claude-haiku-5-5", g: Generation{Thinking: Thinking{Mode: ThinkBudget, Budget: 1024}}, field: "max_tokens", patch: map[string]any{"thinking": map[string]any{"type": "adaptive"}}},
		"gemini default":     {id: "gemini", model: "gemini-3.5-flash-lite", field: "max_tokens", patch: map[string]any{"reasoning_effort": "minimal"}},
		"gemini low default": {id: "gemini", model: "gemini-4-neon", field: "max_tokens", patch: map[string]any{"reasoning_effort": "low"}},
		"gemini 2.5 default": {id: "gemini", model: "gemini-2.5-flash-lite", field: "max_tokens", patch: map[string]any{"reasoning_effort": "none"}},
		"gemini legacy":      {id: "gemini", model: "gemini-2.0-flash", field: "max_tokens", patch: map[string]any{}},
		"gemini effort": {id: "gemini", model: "gemini-helium", field: "max_tokens",
			g:     Generation{Thinking: Thinking{Mode: ThinkEffort, Effort: "xhigh"}},
			patch: map[string]any{"reasoning_effort": "xhigh"}},
		"gemini thinking_level extra": {id: "gemini", model: "gemini-3.5-flash-lite", field: "max_tokens",
			g:     Generation{ExtraBody: map[string]any{"extra_body": map[string]any{"google": map[string]any{"thinking_config": map[string]any{"thinking_level": "high"}}}}},
			patch: map[string]any{"extra_body": map[string]any{"google": map[string]any{"thinking_config": map[string]any{"thinking_level": "high"}}}}},
		"settings": {id: "deepseek", model: "deepseek-v4-pro", field: "max_tokens",
			g:     Generation{Temperature: &temperature, MaxOutputTokens: &most, ResponseFormat: ResponseJSON, Thinking: Thinking{Mode: ThinkOn}, ExtraBody: map[string]any{"top_p": nil}},
			patch: map[string]any{"temperature": 0.5, "thinking": map[string]any{"type": "enabled"}, "top_p": nil}},
		"a server with settings": {id: "custom-2", model: "m", field: "max_tokens", g: Generation{ExtraBody: map[string]any{"temperature": nil}},
			patch: map[string]any{"temperature": nil, "chat_template_kwargs": map[string]any{"enable_thinking": false}}},
	} {
		p, _ := LookupPreset(tc.id)
		p.Generation = tc.g
		field, patch, ok := p.Shape(tc.model)
		if !ok || field != tc.field || !reflect.DeepEqual(patch, tc.patch) {
			t.Errorf("%s: %q %v %v", name, field, patch, ok)
		}
	}
	custom, _ := LookupPreset(Custom)
	if _, _, ok := custom.Shape("m"); ok {
		t.Error("a shape for an unknown server")
	}
	if p, _ := LookupPreset("anthropic"); len(p.ExtraBody) == 0 {
		t.Error("the preset changed")
	}
}
