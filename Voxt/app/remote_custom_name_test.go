package main

import (
	"strings"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/llm"
	"github.com/sgl-project/sglang-omni/Voxt/internal/local"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

// TestCustomServiceNamesUseModelIDOrHost: a custom service is named by its
// configured model ID, or by the endpoint host when the model ID is empty.
// The selector and the service card share setupName/customServiceName, and
// no API key belongs in either name.
func TestCustomServiceNamesUseModelIDOrHost(t *testing.T) {
	for _, tc := range []struct {
		id, model, endpoint, want string
	}{
		{llm.Custom, "model-a", "https://a.example/v1", "model-a (1)"},
		{"custom-2", "model-b", "https://b.example/v1", "model-b (2)"},
		{"custom-3", "", "https://c.example/v1", "c.example (3)"},
		{"custom-3", "", "http://127.0.0.1:11434/v1", "127.0.0.1 (3)"},
	} {
		p := settings.Provider{ID: tc.id, Model: tc.model, Endpoint: tc.endpoint}
		if got := setupName(local.LLM, p); got != tc.want {
			t.Errorf("%s model=%q endpoint=%q: setupName = %q, want %q", tc.id, tc.model, tc.endpoint, got, tc.want)
		}
		sv := lookupService(local.LLM, tc.id)
		card := buildRemoteProviderCardState(i18n.NewTranslator("en"), remoteServiceStateInput{Service: sv, Setup: p, Configured: true})
		if card.Name != tc.want {
			t.Errorf("%s: card.Name = %q, want %q", tc.id, card.Name, tc.want)
		}
		if card.Model == "" || !strings.Contains(card.Model, "OpenAI-compatible") {
			t.Errorf("%s: card.Model = %q, want the secondary OpenAI-compatible description", tc.id, card.Model)
		}
		if strings.Contains(card.Name+card.Model, "sk-secret") {
			t.Errorf("%s: an API key reached the display name: %q %q", tc.id, card.Name, card.Model)
		}
	}
}
