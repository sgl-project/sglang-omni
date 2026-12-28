package providers

import (
	"slices"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/llm"
)

// TestProviderDefaultsAreCurrentAndNotRetired pins the defaults checked against
// the providers' official model and deprecation pages on 2026-12-27.
func TestProviderDefaultsAreCurrentAndNotRetired(t *testing.T) {
	retired := map[string]bool{
		"gemini-2.5-flash":                        true,
		"gemini-2.5-pro":                          true,
		"grok-4":                                  true,
		"grok-4-1-fast-non-reasoning":             true,
		"llama-3.1-8b-instant":                    true,
		"llama-3.3-70b-versatile":                 true,
		"meta-llama/Llama-3.3-70B-Instruct-Turbo": true,
		"qwen/qwen3-32b":                          true,
		"deepseek-ai/DeepSeek-V3":                 true,
		"voxtral-mini-latest":                     true,
	}
	check := func(id, model string, models []string) {
		t.Helper()
		if model == "" {
			return
		}
		if retired[model] {
			t.Errorf("%s defaults to retired model %q", id, model)
		}
		if !slices.Contains(models, model) {
			t.Errorf("%s default %q is missing from its model list", id, model)
		}
	}
	wantLLM := map[string]string{
		"gemini":   "gemini-3.5-flash-lite",
		"xai":      "grok-4.3",
		"groq":     "openai/gpt-oss-120b",
		"together": "deepseek-ai/DeepSeek-V4.1-Flash-1017",
	}
	for id, want := range wantLLM {
		p, ok := llm.LookupPreset(id)
		if !ok {
			t.Fatalf("missing preset %s", id)
		}
		check(p.ID, p.DefaultModel, p.Models)
		if p.DefaultModel != want {
			t.Errorf("%s default = %q, want %q", p.ID, p.DefaultModel, want)
		}
	}
	for _, p := range SpeechPresets() {
		if p.ID == "mistral" {
			check(p.ID, p.Model, p.Models)
			if p.Model != "voxtral-mini-transcribe-3-1" {
				t.Errorf("mistral default = %q, want voxtral-mini-transcribe-3-1", p.Model)
			}
		}
	}
	for id, effort := range map[string]string{"gemini": "minimal", "groq": "low"} {
		p, ok := llm.LookupPreset(id)
		if !ok {
			t.Fatalf("missing preset %s", id)
		}
		if got := p.ExtraBody["reasoning_effort"]; got != effort {
			t.Errorf("%s reasoning_effort = %v, want %q", id, got, effort)
		}
	}
}
