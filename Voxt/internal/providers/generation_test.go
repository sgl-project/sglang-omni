package providers

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/llm"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

// TestCapabilities: each service shows the fields Voxt 1.x showed for it.
func TestCapabilities(t *testing.T) {
	for _, c := range []struct {
		id, model string
		modes     []string
		efforts   []string
		check     func(GenCaps) bool
	}{
		{"openai", "", []string{"", "effort"}, effortsOpenAI, func(c GenCaps) bool { return c.Verbosity && c.Logprobs && c.ResponseFormat && !c.TopK }},
		{"custom", "", []string{"", "effort"}, effortsCustom, func(c GenCaps) bool { return c.Verbosity && slices.Contains(c.Efforts, "max") }},
		{"custom-2", "", []string{"", "effort"}, effortsCustom, func(c GenCaps) bool { return c.Verbosity && slices.Contains(c.Efforts, "max") }},
		{"xai", "", []string{"", "effort"}, []string{"none", "low", "medium"}, func(c GenCaps) bool { return c.Penalties && c.Logprobs && c.ResponseFormat }},
		{"xai", "grok-4.5", []string{"", "effort"}, []string{"low", "medium", "high"}, nil},
		{"xai", "grok-4.6", []string{"", "effort"}, []string{"low", "medium", "high", "xhigh"}, nil},
		{"xai", " GROK-4.7 ", []string{"", "effort"}, []string{"low", "medium", "high", "xhigh"}, nil},
		{"xai", "grok-4-1-fast-non-reasoning", nil, nil, nil},
		{"xai", "proxy-alias", []string{"", "effort"}, effortsOpenAI, nil},
		{"anthropic", "", []string{"", "budget"}, nil, func(c GenCaps) bool { return c.TopK && !c.ResponseFormat }},
		{"gemini", "", []string{"", "effort"}, []string{"minimal", "low", "medium", "high"}, func(c GenCaps) bool { return c.TopK && c.ResponseFormat }},
		{"gemini", "gemini-3.5-flash-lite", []string{"", "effort"}, []string{"minimal", "low", "medium", "high"}, nil},
		{"gemini", "gemini-helium", []string{"", "effort"}, []string{"minimal", "low", "medium", "high", "xhigh"}, nil},
		{"gemini", "gemini-3.8-flash", []string{"", "effort"}, []string{"low", "medium", "high"}, nil},
		{"gemini", "gemini-4-neon", []string{"", "effort"}, []string{"low", "medium", "high", "xhigh"}, nil},
		{"gemini", "gemini-4-hydrogen", []string{"", "effort"}, []string{"low", "medium", "high", "xhigh"}, nil},
		{"gemini", "gemini-4-carbon", []string{"", "effort"}, []string{"low", "medium", "high"}, nil},
		{"gemini", "gemini-3.1-pro-preview", []string{"", "effort"}, []string{"low", "medium", "high"}, nil},
		{"gemini", "gemini-2.5-flash-lite", []string{"", "off", "effort", "budget"}, []string{"low", "medium", "high"}, nil},
		{"gemini", "gemini-2.5-pro", []string{"", "effort", "budget"}, []string{"low", "medium", "high"}, nil},
		{"gemini", "gemini-2.0-flash", nil, nil, nil},
		{"gemini", "gemini-5-preview", []string{"", "effort"}, []string{"minimal", "low", "medium", "high", "xhigh"}, nil},
		{"ollama", "", []string{"", "off", "on", "effort"}, []string{"low", "medium", "high"}, func(c GenCaps) bool {
			return c.KeepAlive && c.JSONSchema && c.MinP && c.Seed && c.Penalties
		}},
		{"omlx", "", nil, nil, func(c GenCaps) bool { return c.IncludeUsage && c.JSONSchema && c.TopK }},
		{"lmstudio", "", nil, nil, func(c GenCaps) bool { return !c.IncludeUsage && !c.JSONSchema && c.TopK }},
		{"deepseek", "", []string{"", "off", "on", "effort"}, []string{"none", "low", "high", "max"}, nil},
		{"dashscope", "", []string{"", "off", "on", "effort", "budget"}, effortsOpenAI, func(c GenCaps) bool { return c.Penalties }},
		{"moonshot", "", []string{"", "effort", "budget"}, effortsOpenAI, nil},
		{"stepfun", "step-2", []string{"off"}, nil, func(c GenCaps) bool { return c.FrequencyOnly && !c.Penalties }},
		{"stepfun", "step-3.5-flash-2603", []string{"off", "effort"}, []string{"low", "high"}, nil},
		{"minimax", "", nil, nil, func(c GenCaps) bool { return c.Penalties && c.MaxOutputTokens && c.ExtraBody }},
	} {
		got := Capabilities(c.id, c.model)
		if !slices.Equal(got.ThinkModes, c.modes) || !slices.Equal(got.Efforts, c.efforts) || c.check != nil && !c.check(got) {
			t.Errorf("%s %s: %+v", c.id, c.model, got)
		}
	}
}

func ptr[T any](v T) *T { return &v }

// TestGenerationSettings: a setup's settings reach its request (through
// Config), JSON fields parsed; one that is not a JSON object is refused
// on save; unset settings stay out of settings.json.
func TestGenerationSettings(t *testing.T) {
	g := settings.Generation{MaxOutputTokens: ptr(131072), Temperature: ptr(0.0), TopP: ptr(0.9),
		Thinking: llm.ThinkEffort, ThinkingEffort: "none", ThinkingOffUnder: 200, ExtraBodyJSON: `{"user":"me"}`}
	p, err := Config(settings.Provider{ID: llm.Custom, Endpoint: "https://example.com/v1", Model: "m", Generation: g}).Resolve()
	if err != nil {
		t.Fatal(err)
	}
	pg := p.Generation
	if *pg.MaxOutputTokens != 131072 || *pg.Temperature != 0 || *pg.TopP != 0.9 || pg.Thinking.Mode != llm.ThinkEffort ||
		pg.Thinking.Effort != "none" || pg.ThinkOffUnder != 200 || pg.ExtraBody["user"] != "me" {
		t.Errorf("generation %+v", pg)
	}
	if err := CheckGeneration(g); err != nil {
		t.Error(err)
	}
	for _, bad := range []settings.Generation{{ExtraBodyJSON: "[1]"}, {JSONSchema: "null"}} {
		if CheckGeneration(bad) == nil {
			t.Errorf("accepted %+v", bad)
		}
	}
	raw, _ := json.Marshal(settings.Provider{ID: "openai"})
	if strings.Contains(string(raw), "generation") {
		t.Errorf("unset settings saved: %s", raw)
	}
}

// TestAPIFormat: only OpenAI and custom services offer the Responses API
// and only Anthropic the Messages API, Chat Completions first; a setup
// passes its choice and its prompt caching on, and one saved before the
// option existed stays on chat completions.
func TestAPIFormat(t *testing.T) {
	for _, pr := range llm.Presets() {
		var want []string
		switch pr.ID {
		case "openai", llm.Custom:
			want = []string{"", llm.APIResponses}
		case "anthropic":
			want = []string{"", llm.APIMessages}
		}
		if got := Capabilities(pr.ID, "").APIFormats; !slices.Equal(got, want) {
			t.Errorf("%s: APIFormats %q", pr.ID, got)
		}
	}
	cfg := Config(settings.Provider{ID: "anthropic", APIFormat: llm.APIMessages, Generation: settings.Generation{PromptCache: true}})
	if cfg.API != llm.APIMessages || !cfg.Generation.PromptCache {
		t.Errorf("Anthropic: API %q, prompt cache %v", cfg.API, cfg.Generation.PromptCache)
	}
	if g := Config(settings.Provider{ID: "openai", Generation: settings.Generation{OutputCapRatio: 2, WarmUp: true}}).Generation; g.OutputPerInput != 2 || !g.WarmUp {
		t.Errorf("cap and warm-up: %+v", g)
	}
	if g := Config(settings.Provider{ID: "openai", Generation: settings.Generation{OutputCapRatio: -1}}).Generation; g.OutputPerInput != 0 {
		t.Errorf("a cap below zero: %v", g.OutputPerInput)
	}
	if api := Config(settings.Provider{ID: "openai", APIFormat: llm.APIResponses}).API; api != llm.APIResponses {
		t.Errorf("API %q", api)
	}
	var old settings.Provider
	if err := json.Unmarshal([]byte(`{"id":"openai","model":"gpt-4.1-mini"}`), &old); err != nil {
		t.Fatal(err)
	}
	if api := Config(old).API; api != "" {
		t.Errorf("an old setup: API %q", api)
	}
	raw, _ := json.Marshal(old)
	if strings.Contains(string(raw), "apiFormat") {
		t.Errorf("the default is written: %s", raw)
	}
}

// TestCapabilitiesMatchRequestMapping: every non-default thinking mode that
// Capabilities exposes for a preset emits a thinking field on the wire
// (except StepFun's ThinkOff, which is the UI's sole placeholder when no
// effort applies).
func TestCapabilitiesMatchRequestMapping(t *testing.T) {
	type target struct {
		id, model string
	}
	var targets []target
	for _, p := range llm.Presets() {
		if p.SignIn {
			continue
		}
		model := p.DefaultModel
		if model == "" {
			model = "test-model"
		}
		targets = append(targets, target{p.ID, model})
	}
	targets = append(targets,
		target{"custom-2", "test-model"},
		target{"xai", "grok-4.6"},
		target{"stepfun", "step-3.5-flash-2603"},
	)

	var lastBody map[string]any
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		lastBody = nil
		_ = json.NewDecoder(r.Body).Decode(&lastBody)
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"choices":[{"message":{"content":"ok"},"finish_reason":"stop"}]}`))
	}))
	defer srv.Close()

	hasThinking := func(b map[string]any) bool {
		for _, k := range []string{"reasoning_effort", "reasoning", "thinking", "enable_thinking", "thinking_budget"} {
			if b[k] != nil {
				return true
			}
		}
		if eb, _ := b["extra_body"].(map[string]any); eb != nil {
			if g, _ := eb["google"].(map[string]any); g != nil && g["thinking_config"] != nil {
				return true
			}
		}
		return false
	}

	for _, tc := range targets {
		caps := Capabilities(tc.id, tc.model)
		for _, mode := range caps.ThinkModes {
			if mode == llm.ThinkDefault || (tc.id == "stepfun" && mode == llm.ThinkOff) {
				continue
			}
			gen := settings.Generation{Thinking: mode}
			if mode == llm.ThinkEffort {
				gen.ThinkingEffort = caps.Efforts[0]
			}
			if mode == llm.ThinkBudget {
				gen.ThinkingBudget = 1024
			}
			p, err := Config(settings.Provider{
				ID: tc.id, Endpoint: srv.URL + "/v1", Model: tc.model, Generation: gen,
			}).Resolve()
			if err != nil {
				t.Fatalf("%s (%s) mode=%s resolve: %v", tc.id, tc.model, mode, err)
			}
			_, err = llm.NewOpenAI(p, "test-key", srv.Client()).Chat(t.Context(), llm.Request{
				Messages: []llm.Message{{Role: llm.User, Content: "hi"}},
			})
			if err != nil {
				t.Fatalf("%s (%s) mode=%s chat: %v", tc.id, tc.model, mode, err)
			}
			if !hasThinking(lastBody) {
				t.Errorf("%s (%s) exposes ThinkMode %q in Capabilities, but request body had no thinking field: %v",
					tc.id, tc.model, mode, lastBody)
			}
		}
	}
}

// TestGeminiThinkingEffort (#6107): every thinking mode and effort that
// Capabilities exposes for a Gemini model sends the matching wire parameter
// without combining mutually exclusive reasoning_effort and thinking_config.
func TestGeminiThinkingEffort(t *testing.T) {
	pr, ok := llm.LookupPreset("gemini")
	if !ok {
		t.Fatal("missing gemini preset")
	}
	models := append([]string{""}, pr.Models...)
	models = append(models, "gemini-2.5-flash-lite", "gemini-2.5-pro", "gemini-2.0-flash", "gemini-5-preview")

	var got map[string]any
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		got = nil
		_ = json.NewDecoder(r.Body).Decode(&got)
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"choices":[{"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}]}`))
	}))
	defer srv.Close()

	send := func(model string, g settings.Generation) map[string]any {
		t.Helper()
		b, err := NewLLM(settings.Provider{ID: "gemini", Endpoint: srv.URL + "/v1", Model: model, Generation: g}, "k", srv.Client())
		if err != nil {
			t.Fatal(err)
		}
		if _, err := b.Chat(context.Background(), llm.Request{Messages: []llm.Message{{Role: llm.User, Content: "hi"}}}); err != nil {
			t.Fatalf("model %q %+v: %v", model, g, err)
		}
		return got
	}

	for _, model := range models {
		caps := Capabilities("gemini", model)
		minEffort := llm.GeminiThinking(model).MinEffort
		body := send(model, settings.Generation{})
		if minEffort == "" {
			if body["reasoning_effort"] != nil {
				t.Errorf("model %q default sent reasoning_effort=%v", model, body["reasoning_effort"])
			}
		} else if body["reasoning_effort"] != minEffort {
			t.Errorf("model %q default reasoning_effort=%v, want %q", model, body["reasoning_effort"], minEffort)
		}
		for _, mode := range caps.ThinkModes {
			switch mode {
			case llm.ThinkOff:
				body := send(model, settings.Generation{Thinking: llm.ThinkOff})
				if body["reasoning_effort"] != minEffort || body["extra_body"] != nil {
					t.Errorf("model %q off: %v", model, body)
				}
			case llm.ThinkEffort:
				for _, effort := range caps.Efforts {
					body := send(model, settings.Generation{Thinking: llm.ThinkEffort, ThinkingEffort: effort})
					if body["reasoning_effort"] != effort || body["extra_body"] != nil {
						t.Errorf("model %q effort %q: %v", model, effort, body)
					}
				}
			case llm.ThinkBudget:
				body := send(model, settings.Generation{Thinking: llm.ThinkBudget, ThinkingBudget: 1024})
				if body["reasoning_effort"] != nil || body["extra_body"] == nil {
					t.Errorf("model %q budget: %v", model, body)
				}
			}
		}
	}
}
