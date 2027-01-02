package voxtcore

import (
	"encoding/json"
	"maps"
	"strings"

	"github.com/sgl-project/sglang-omni/Voxt/internal/codexauth"
	"github.com/sgl-project/sglang-omni/Voxt/internal/llm"
)

const (
	WireAPIChatCompletions   = "chat_completions"
	WireAPIResponses         = "responses"
	WireAPIAnthropicMessages = "anthropic_messages"

	AuthKindBearer       = "bearer"
	AuthKindHeader       = "header"
	AuthKindOAuthRefresh = "oauth_refresh"
	AuthKindNone         = "none"
)

// LLMPlanRequest asks the Go core to compile a secret-free execution plan for
// a remote language model so the zero-Go iOS Keyboard Extension can execute
// any preset (Chat Completions, Responses SSE, Anthropic Messages, OAuth2
// refresh-token sessions, custom headers, thinking-off extras) generically
// without provider-specific conditionals in Swift.
type LLMPlanRequest struct {
	Preset  string `json:"preset,omitempty"`
	BaseURL string `json:"baseURL,omitempty"`
	Model   string `json:"model,omitempty"`
	API     string `json:"api,omitempty"`
	// Key is accepted for request-shape compatibility but NEVER copied into the plan.
	Key string `json:"key,omitempty"`
}

// LLMOAuthRefreshPlan describes how a generic executor exchanges a stored
// refresh-token session blob from the shared Keychain for a short-lived Bearer
// access token and persists any rotated refresh token back to Keychain.
type LLMOAuthRefreshPlan struct {
	TokenEndpoint      string `json:"tokenEndpoint"`
	ClientID           string `json:"clientID"`
	ContentType        string `json:"contentType"`
	RefreshField       string `json:"refreshField"`
	AccountField       string `json:"accountField,omitempty"`
	EmailField         string `json:"emailField,omitempty"`
	AccountHeader      string `json:"accountHeader,omitempty"`
	ClientIDField      string `json:"clientIDField,omitempty"`
	TokenEndpointField string `json:"tokenEndpointField,omitempty"`
	ResourceField      string `json:"resourceField,omitempty"`
	ModeField          string `json:"modeField,omitempty"`
}

// LLMAuthPlan declares how the stored secret is attached to an HTTP request.
type LLMAuthPlan struct {
	Kind       string               `json:"kind"`
	HeaderName string               `json:"headerName,omitempty"`
	OAuth      *LLMOAuthRefreshPlan `json:"oauth,omitempty"`
}

// ResolvedLLMPlan is a deterministic, secret-free wire plan compiled from Go's
// declarative LLM presets (`internal/llm/presets.json`).
type ResolvedLLMPlan struct {
	Preset                   string            `json:"preset"`
	Model                    string            `json:"model"`
	WireAPI                  string            `json:"wireAPI"`
	Endpoint                 string            `json:"endpoint"`
	Auth                     LLMAuthPlan       `json:"auth"`
	Headers                  map[string]string `json:"headers,omitempty"`
	ExtraBodyJSON            string            `json:"extraBodyJSON,omitempty"`
	MaxTokensField           string            `json:"maxTokensField,omitempty"`
	BareBody                 bool              `json:"bareBody,omitempty"`
	StreamRequired           bool              `json:"streamRequired,omitempty"`
	SupportsPredictedOutputs bool              `json:"supportsPredictedOutputs,omitempty"`
	KeyOptional              bool              `json:"keyOptional,omitempty"`
	SkipPrewarm              bool              `json:"skipPrewarm,omitempty"`
}

// ResolveLLMPlan compiles req into a deterministic, secret-free ResolvedLLMPlan.
func ResolveLLMPlan(req LLMPlanRequest) (ResolvedLLMPlan, error) {
	presetID := strings.TrimSpace(req.Preset)
	if presetID == "" {
		return ResolvedLLMPlan{}, &Error{Code: CodeConfig, Message: "language model provider is required"}
	}
	apiFormat := strings.TrimSpace(req.API)
	rawBase := strings.TrimRight(strings.TrimSpace(req.BaseURL), "/")
	if apiFormat == "" {
		switch {
		case strings.HasSuffix(rawBase, "/responses"):
			apiFormat = llm.APIResponses
		case strings.HasSuffix(rawBase, "/messages"):
			apiFormat = llm.APIMessages
		}
	}

	resolved, err := (llm.ProviderConfig{
		ID:      presetID,
		BaseURL: req.BaseURL,
		Model:   req.Model,
		API:     apiFormat,
	}).Resolve()
	if err != nil {
		return ResolvedLLMPlan{}, err
	}

	wireAPI := WireAPIChatCompletions
	path := "/chat/completions"
	switch resolved.API {
	case llm.APIResponses:
		wireAPI = WireAPIResponses
		path = "/responses"
	case llm.APIMessages:
		wireAPI = WireAPIAnthropicMessages
		path = "/messages"
	}

	headers := map[string]string{}
	if llm.UserAgent != "" {
		headers["User-Agent"] = llm.UserAgent
	}
	maps.Copy(headers, resolved.Headers)

	endpoint := resolved.BaseURL + path
	var auth LLMAuthPlan
	switch {
	case resolved.SignIn:
		tokenEndpoint := codexauth.TokenEndpoint(strings.TrimSpace(req.Key))
		if tokenEndpoint == "" {
			tokenEndpoint = activeCodexEndpoints().Token
		}
		auth = LLMAuthPlan{
			Kind: AuthKindOAuthRefresh,
			OAuth: &LLMOAuthRefreshPlan{
				TokenEndpoint:      tokenEndpoint,
				ClientID:           codexauth.IssuedClientID(strings.TrimSpace(req.Key)),
				ContentType:        "application/x-www-form-urlencoded",
				RefreshField:       "r",
				AccountField:       "a",
				EmailField:         "e",
				ClientIDField:      "cid",
				TokenEndpointField: "tu",
				ResourceField:      "res",
				ModeField:          "m",
			},
		}
	case wireAPI == WireAPIAnthropicMessages:
		auth = LLMAuthPlan{
			Kind:       AuthKindHeader,
			HeaderName: "x-api-key",
		}
		if _, ok := headers["anthropic-version"]; !ok {
			headers["anthropic-version"] = "2023-06-01"
		}
	default:
		auth = LLMAuthPlan{Kind: AuthKindBearer}
	}

	model := strings.TrimSpace(resolved.DefaultModel)
	if model == "" {
		return ResolvedLLMPlan{}, &Error{Code: CodeConfig, Message: "language model is required"}
	}

	var extraBodyJSON string
	if len(resolved.ExtraBody) > 0 {
		extra := make(map[string]any, len(resolved.ExtraBody))
		for k, v := range resolved.ExtraBody {
			if m, ok := v.(map[string]any); ok {
				cp := make(map[string]any, len(m))
				maps.Copy(cp, m)
				extra[k] = cp
			} else {
				extra[k] = v
			}
		}
		normalizePresetExtraBody(resolved.ID, model, extra)
		if len(extra) > 0 {
			raw, err := json.Marshal(extra)
			if err != nil {
				return ResolvedLLMPlan{}, err
			}
			extraBodyJSON = string(raw)
		}
	}

	maxTokensField := resolved.MaxTokensField
	if maxTokensField == "" {
		maxTokensField = "max_tokens"
	}
	return ResolvedLLMPlan{
		Preset:                   resolved.ID,
		Model:                    model,
		WireAPI:                  wireAPI,
		Endpoint:                 endpoint,
		Auth:                     auth,
		Headers:                  headers,
		ExtraBodyJSON:            extraBodyJSON,
		MaxTokensField:           maxTokensField,
		BareBody:                 resolved.SignIn,
		StreamRequired:           resolved.SignIn,
		SupportsPredictedOutputs: wireAPI == WireAPIChatCompletions && llmPlanSupportsPredictedOutputs(resolved.ID, resolved.BaseURL, model),
		KeyOptional:              resolved.KeyOptional,
		SkipPrewarm:              resolved.SignIn,
	}, nil
}

func normalizePresetExtraBody(presetID, model string, extra map[string]any) {
	m := strings.ToLower(strings.TrimSpace(model))
	switch strings.ToLower(strings.TrimSpace(presetID)) {
	case "gemini":
		if eff, _ := extra["reasoning_effort"].(string); eff == "none" || eff == "minimal" {
			if minEff := llm.GeminiThinking(model).MinEffort; minEff != "" {
				extra["reasoning_effort"] = minEff
			} else {
				delete(extra, "reasoning_effort")
			}
		}
	case "anthropic":
		if t, _ := extra["thinking"].(map[string]any); t["type"] == "disabled" {
			switch {
			case strings.HasPrefix(m, "claude-sonnet-5-5"):
				extra["thinking"] = map[string]any{"type": "between_tools"}
			case strings.HasPrefix(m, "claude-opus-5-5"), strings.HasPrefix(m, "claude-fable-"), strings.HasPrefix(m, "claude-mythos-"):
				delete(extra, "thinking")
			}
		}
	}
}

func llmPlanSupportsPredictedOutputs(presetID, baseURL, model string) bool {
	if strings.ToLower(strings.TrimSpace(presetID)) != "openai" && !strings.Contains(strings.ToLower(baseURL), "api.openai.com") {
		return false
	}
	m := strings.ToLower(strings.TrimSpace(model))
	return m == "gpt-4.1-mini" || m == "gpt-4.1" || m == "gpt-4.1-nano" || m == "gpt-4o" || m == "gpt-4o-mini"
}
