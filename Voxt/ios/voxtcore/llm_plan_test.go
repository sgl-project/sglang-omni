package voxtcore

import (
	"encoding/base64"
	"encoding/json"
	"strings"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/codexauth"
	"github.com/sgl-project/sglang-omni/Voxt/internal/llm"
)

func TestResolveLLMPlan_AllDialectsAndSecretFree(t *testing.T) {
	t.Run("codex_responses_oauth_refresh", func(t *testing.T) {
		plan, err := ResolveLLMPlan(LLMPlanRequest{
			Preset: "codex",
			Key:    "SUPER_SECRET_REFRESH_BLOB_DO_NOT_LEAK",
		})
		if err != nil {
			t.Fatalf("ResolveLLMPlan(codex) error: %v", err)
		}
		if plan.WireAPI != "responses" {
			t.Fatalf("want wireAPI=responses, got %q", plan.WireAPI)
		}
		if plan.Endpoint != "https://api.openai.com/v1/responses" {
			t.Fatalf("unexpected endpoint: %q", plan.Endpoint)
		}
		if plan.Auth.Kind != "oauth_refresh" || plan.Auth.OAuth == nil {
			t.Fatalf("expected oauth_refresh auth, got %+v", plan.Auth)
		}
		if plan.Auth.OAuth.TokenEndpoint != codexauth.OpenAI.Token {
			t.Fatalf("unexpected tokenEndpoint: %q", plan.Auth.OAuth.TokenEndpoint)
		}
		if plan.Auth.OAuth.ContentType != "application/x-www-form-urlencoded" {
			t.Fatalf("unexpected contentType: %q", plan.Auth.OAuth.ContentType)
		}
		if plan.Auth.OAuth.AccountHeader != "" {
			t.Fatalf("SIWC plan must not send accountHeader: %q", plan.Auth.OAuth.AccountHeader)
		}
		if !plan.BareBody || !plan.StreamRequired || !plan.SkipPrewarm {
			t.Fatalf("expected bareBody=true streamRequired=true skipPrewarm=true, got %+v", plan)
		}
		if plan.Headers["originator"] != "" {
			t.Fatalf("must not emit originator header, got %+v", plan.Headers)
		}
		raw, _ := json.Marshal(plan)
		if strings.Contains(string(raw), "SUPER_SECRET_REFRESH_BLOB_DO_NOT_LEAK") {
			t.Fatalf("secret leaked into ResolvedLLMPlan: %s", string(raw))
		}
	})

	t.Run("openai_chat_completions_predicted_outputs", func(t *testing.T) {
		plan, err := ResolveLLMPlan(LLMPlanRequest{
			Preset: "openai",
			Model:  "gpt-4.1-mini",
		})
		if err != nil {
			t.Fatalf("ResolveLLMPlan(openai) error: %v", err)
		}
		if plan.WireAPI != "chat_completions" {
			t.Fatalf("want chat_completions, got %q", plan.WireAPI)
		}
		if plan.Endpoint != "https://api.openai.com/v1/chat/completions" {
			t.Fatalf("unexpected endpoint: %q", plan.Endpoint)
		}
		if plan.Auth.Kind != "bearer" {
			t.Fatalf("want bearer auth, got %+v", plan.Auth)
		}
		if plan.MaxTokensField != "max_completion_tokens" {
			t.Fatalf("want max_completion_tokens, got %q", plan.MaxTokensField)
		}
		if !plan.SupportsPredictedOutputs {
			t.Fatalf("expected supportsPredictedOutputs=true for openai gpt-4.1-mini")
		}
	})

	t.Run("anthropic_messages_api", func(t *testing.T) {
		plan, err := ResolveLLMPlan(LLMPlanRequest{
			Preset: "anthropic",
			API:    llm.APIMessages,
		})
		if err != nil {
			t.Fatalf("ResolveLLMPlan(anthropic messages) error: %v", err)
		}
		if plan.WireAPI != "anthropic_messages" {
			t.Fatalf("want anthropic_messages, got %q", plan.WireAPI)
		}
		if plan.Endpoint != "https://api.anthropic.com/v1/messages" {
			t.Fatalf("unexpected endpoint: %q", plan.Endpoint)
		}
		if plan.Auth.Kind != "header" || plan.Auth.HeaderName != "x-api-key" {
			t.Fatalf("want x-api-key header auth, got %+v", plan.Auth)
		}
		if plan.Headers["anthropic-version"] != "2023-06-01" {
			t.Fatalf("want anthropic-version header, got %+v", plan.Headers)
		}
		if !strings.Contains(plan.ExtraBodyJSON, `"disabled"`) {
			t.Fatalf("expected thinking disabled extraBodyJSON, got %q", plan.ExtraBodyJSON)
		}
	})

	t.Run("openrouter_custom_headers_and_deepseek_extra_body", func(t *testing.T) {
		orPlan, err := ResolveLLMPlan(LLMPlanRequest{Preset: "openrouter"})
		if err != nil {
			t.Fatalf("openrouter error: %v", err)
		}
		if orPlan.Headers["HTTP-Referer"] == "" || orPlan.Headers["X-Title"] != "Voxt" {
			t.Fatalf("expected openrouter headers, got %+v", orPlan.Headers)
		}
		dsPlan, err := ResolveLLMPlan(LLMPlanRequest{Preset: "deepseek"})
		if err != nil {
			t.Fatalf("deepseek error: %v", err)
		}
		if !strings.Contains(dsPlan.ExtraBodyJSON, `"thinking"`) {
			t.Fatalf("expected deepseek extraBodyJSON thinking toggle, got %q", dsPlan.ExtraBodyJSON)
		}
	})

	t.Run("ollama_key_optional_and_custom_endpoint", func(t *testing.T) {
		ol, err := ResolveLLMPlan(LLMPlanRequest{Preset: "ollama", BaseURL: "http://localhost:11434"})
		if err != nil {
			t.Fatalf("ollama error: %v", err)
		}
		if !ol.KeyOptional || ol.Endpoint != "http://localhost:11434/v1/chat/completions" {
			t.Fatalf("unexpected ollama plan: %+v", ol)
		}
		cust, err := ResolveLLMPlan(LLMPlanRequest{Preset: "custom-2", BaseURL: "https://llm.example.com/v1", Model: "my-model"})
		if err != nil {
			t.Fatalf("custom-2 error: %v", err)
		}
		if cust.Endpoint != "https://llm.example.com/v1/chat/completions" || cust.Model != "my-model" {
			t.Fatalf("unexpected custom plan: %+v", cust)
		}
	})

	t.Run("rpc_dispatch_llm_plan", func(t *testing.T) {
		var calls Calls
		params, _ := json.Marshal(LLMPlanRequest{Preset: "codex"})
		out := calls.Call("", MethodLLMPlan, params)
		var resp struct {
			Result *ResolvedLLMPlan `json:"result"`
			Error  *Error           `json:"error"`
		}
		if err := json.Unmarshal(out, &resp); err != nil {
			t.Fatalf("unmarshal reply: %v", err)
		}
		if resp.Error != nil || resp.Result == nil {
			t.Fatalf("unexpected RPC reply: %s", string(out))
		}
		if resp.Result.WireAPI != "responses" || resp.Result.Auth.Kind != "oauth_refresh" {
			t.Fatalf("unexpected RPC plan: %+v", resp.Result)
		}
	})

	t.Run("codex_siwc_plan_uses_public_api_without_codex_headers", func(t *testing.T) {
		raw, _ := json.Marshal(map[string]any{
			"v":   2,
			"m":   codexauth.ModeSIWC,
			"r":   "rt-siwc-secret",
			"cid": "oaiapp_plan_1",
			"hid": "urn:uuid:11111111-2222-4333-8444-555555555555",
			"res": codexauth.SIWCResource,
			"tu":  codexauth.OpenAISIWC.Token,
		})
		blob := base64.RawURLEncoding.EncodeToString(raw)
		plan, err := ResolveLLMPlan(LLMPlanRequest{
			Preset: "codex",
			Key:    blob,
		})
		if err != nil {
			t.Fatalf("ResolveLLMPlan(siwc) error: %v", err)
		}
		if plan.Endpoint != "https://api.openai.com/v1/responses" {
			t.Fatalf("endpoint = %q, want https://api.openai.com/v1/responses", plan.Endpoint)
		}
		if plan.Headers["originator"] != "" {
			t.Fatalf("SIWC plan must omit originator header: %+v", plan.Headers)
		}
		if plan.Headers["User-Agent"] != llm.UserAgent {
			t.Fatalf("SIWC User-Agent = %q, want %q", plan.Headers["User-Agent"], llm.UserAgent)
		}
		if plan.Auth.OAuth == nil {
			t.Fatalf("expected OAuth refresh plan")
		}
		if plan.Auth.OAuth.TokenEndpoint != codexauth.OpenAISIWC.Token || plan.Auth.OAuth.ContentType != "application/x-www-form-urlencoded" {
			t.Fatalf("unexpected OAuth plan: %+v", plan.Auth.OAuth)
		}
		if plan.Auth.OAuth.ClientIDField != "cid" || plan.Auth.OAuth.TokenEndpointField != "tu" || plan.Auth.OAuth.ResourceField != "res" || plan.Auth.OAuth.ModeField != "m" {
			t.Fatalf("missing dynamic SIWC field mappings: %+v", plan.Auth.OAuth)
		}
		if plan.Auth.OAuth.AccountHeader != "" {
			t.Fatalf("SIWC plan must not send ChatGPT-Account-ID: %+v", plan.Auth.OAuth)
		}
		encoded, _ := json.Marshal(plan)
		if strings.Contains(string(encoded), "rt-siwc-secret") {
			t.Fatalf("SIWC refresh token leaked into plan: %s", string(encoded))
		}
	})

	t.Run("empty_preset_and_empty_custom_model_fail_explicitly", func(t *testing.T) {
		if _, err := ResolveLLMPlan(LLMPlanRequest{}); err == nil {
			t.Fatalf("expected error for empty LLM preset")
		}
		if _, err := ResolveLLMPlan(LLMPlanRequest{Preset: "custom", BaseURL: "https://example.test/v1"}); err == nil {
			t.Fatalf("expected error for custom LLM preset without model")
		}
	})

	t.Run("gemini_and_anthropic_thinking_off_match_go_generation", func(t *testing.T) {
		g3, err := ResolveLLMPlan(LLMPlanRequest{Preset: "gemini", Model: "gemini-3.5-flash-lite"})
		if err != nil {
			t.Fatalf("gemini-3.5-flash-lite error: %v", err)
		}
		if !strings.Contains(g3.ExtraBodyJSON, `"minimal"`) {
			t.Fatalf("gemini-3.5-flash-lite must use minimal effort, got %q", g3.ExtraBodyJSON)
		}
		g25p, err := ResolveLLMPlan(LLMPlanRequest{Preset: "gemini", Model: "gemini-2.5-pro"})
		if err != nil {
			t.Fatalf("gemini-2.5-pro error: %v", err)
		}
		if !strings.Contains(g25p.ExtraBodyJSON, `"low"`) {
			t.Fatalf("gemini-2.5-pro must use low effort, got %q", g25p.ExtraBodyJSON)
		}
		g25f, err := ResolveLLMPlan(LLMPlanRequest{Preset: "gemini", Model: "gemini-2.5-flash"})
		if err != nil {
			t.Fatalf("gemini-2.5-flash error: %v", err)
		}
		if !strings.Contains(g25f.ExtraBodyJSON, `"none"`) {
			t.Fatalf("gemini-2.5-flash must keep reasoning_effort:none, got %q", g25f.ExtraBodyJSON)
		}
		g20, err := ResolveLLMPlan(LLMPlanRequest{Preset: "gemini", Model: "gemini-2.0-flash"})
		if err != nil {
			t.Fatalf("gemini-2.0-flash error: %v", err)
		}
		if strings.Contains(g20.ExtraBodyJSON, "reasoning_effort") {
			t.Fatalf("gemini-2.0-flash must drop reasoning_effort, got %q", g20.ExtraBodyJSON)
		}

		s55, err := ResolveLLMPlan(LLMPlanRequest{Preset: "anthropic", Model: "claude-sonnet-5-5", API: llm.APIMessages})
		if err != nil {
			t.Fatalf("claude-sonnet-5-5 error: %v", err)
		}
		if !strings.Contains(s55.ExtraBodyJSON, `"between_tools"`) {
			t.Fatalf("claude-sonnet-5-5 must rewrite thinking disabled -> between_tools, got %q", s55.ExtraBodyJSON)
		}
		for _, alwaysThink := range []string{"claude-opus-5-5", "claude-fable-1", "claude-mythos-1"} {
			p, err := ResolveLLMPlan(LLMPlanRequest{Preset: "anthropic", Model: alwaysThink, API: llm.APIMessages})
			if err != nil {
				t.Fatalf("%s error: %v", alwaysThink, err)
			}
			if strings.Contains(p.ExtraBodyJSON, `"thinking"`) {
				t.Fatalf("%s must omit thinking field, got %q", alwaysThink, p.ExtraBodyJSON)
			}
		}
		s46, err := ResolveLLMPlan(LLMPlanRequest{Preset: "anthropic", Model: "claude-sonnet-4-6", API: llm.APIMessages})
		if err != nil {
			t.Fatalf("claude-sonnet-4-6 error: %v", err)
		}
		if !strings.Contains(s46.ExtraBodyJSON, `"disabled"`) {
			t.Fatalf("claude-sonnet-4-6 must keep thinking disabled, got %q", s46.ExtraBodyJSON)
		}
	})
}
