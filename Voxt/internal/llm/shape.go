package llm

import (
	"maps"
	"strings"
)

// Shape is what a program that makes its own chat requests to p has to know: the
// field of the token limit, and a JSON merge patch for the body with p's settings.
// ok is false for a user's server without settings, of which nothing is known.
func (p Preset) Shape(model string) (maxTokensField string, patch map[string]any, ok bool) {
	patch = map[string]any{}
	g := p.Generation
	extra := g.ExtraBody
	// The limits and the format of an answer are the program's own.
	g.MaxOutputTokens, g.ResponseFormat, g.Logprobs, g.Stop, g.IncludeUsage, g.ExtraBody = nil, "", false, nil, nil, nil
	p.Generation = g
	applyGeneration(patch, p, model, true)
	custom := IsCustom(p.ID)
	if custom && len(patch) == 0 && len(extra) == 0 {
		return "", nil, false
	}
	if g.Thinking.Mode == ThinkDefault {
		base := maps.Clone(p.ExtraBody)
		if custom { // SGLang's way to turn thinking off, which the program leaves out now
			base = map[string]any{"chat_template_kwargs": map[string]any{"enable_thinking": false}}
		}
		patch = joinPatch(base, patch)
		claudeThinkingOff(patch, model)
		if p.ID == "gemini" {
			geminiDefaultEffort(patch, model)
		}
	}
	if _, set := patch["temperature"]; p.ID == "openai" && !set && !strings.HasPrefix(model, "gpt-4") {
		patch["temperature"] = nil // the models that reason take only their default
	}
	if p.ID == "gemini" {
		geminiClearThinkingConflict(patch, extra)
	}
	maxTokensField = p.MaxTokensField
	if maxTokensField == "" {
		maxTokensField = "max_tokens"
	}
	return maxTokensField, joinPatch(patch, extra), true
}

// joinPatch is the patch that does first and then second. Unlike mergePatch it
// keeps a null, which has to reach the body.
func joinPatch(first, second map[string]any) map[string]any {
	out := maps.Clone(first)
	if out == nil {
		out = map[string]any{}
	}
	for name, value := range second {
		inner, ok := value.(map[string]any)
		if before, both := out[name].(map[string]any); ok && both {
			value = joinPatch(before, inner)
		}
		out[name] = value
	}
	return out
}
