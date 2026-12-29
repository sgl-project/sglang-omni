package llm

import (
	"maps"
	"slices"
	"strings"
)

// Generation is a remote model's request settings, field for field as
// Voxt 1.x's service dialog had them (Generation Settings, Advanced,
// Expert, and a few services' own options). They are written over Voxt's
// own request (applyGeneration): a nil, "" or false field leaves Voxt's
// value, or the service's default.
type Generation struct {
	MaxOutputTokens   *int
	Temperature       *float64
	TopP              *float64
	TopK              *int
	MinP              *float64
	Seed              *int64
	Stop              []string
	PresencePenalty   *float64
	FrequencyPenalty  *float64
	RepetitionPenalty *float64
	Logprobs          bool
	TopLogprobs       *int
	// ResponseFormat is "" (plain text), ResponseJSON or ResponseJSONSchema
	// (JSONSchema: Ollama's and oMLX's).
	ResponseFormat string
	JSONSchema     map[string]any
	Thinking       Thinking
	// ThinkOffUnder: a request whose InputChars is under it uses
	// ThinkDefault (thinking off where the service lets it) instead of
	// Thinking; 0: never.
	ThinkOffUnder int
	Verbosity     string // OpenAI's text verbosity: "low", "medium", "high"
	KeepAlive     string // Ollama's keep_alive ("5m")
	IncludeUsage  *bool  // oMLX's stream_options.include_usage; nil: Voxt's (on)
	// PromptCache marks the system prompt for the service's prompt cache
	// (the Messages API).
	PromptCache bool
	// OutputPerInput caps a request's output at this many times its input
	// (the last user message, EstimateTokens), at least minOutputTokens;
	// 0: no cap. A smaller MaxOutputTokens wins.
	OutputPerInput float64
	// WarmUp: Prefill sends the prompt for one output token when a
	// recording starts, so that the service's prompt cache has it.
	WarmUp bool
	// ExtraBody is applied to the body last as a JSON merge patch (RFC
	// 7386): its keys win, an object merges into the body's, null removes.
	ExtraBody map[string]any
}

// Thinking is whether, and how much, a model thinks before it answers.
type Thinking struct {
	Mode   string // ThinkDefault, ThinkOff, ThinkOn, ThinkEffort or ThinkBudget
	Effort string // ThinkEffort's level: "none", "low", "high"…
	Budget int    // ThinkBudget's tokens; 0: the service's
	// ExposeReasoning: OpenRouter returns the reasoning, which it
	// otherwise leaves out.
	ExposeReasoning bool
	// Cap: a request's Thinking is only an upper bound. Where the
	// preset's settings already think less (ThinkOff, an effort below
	// low, or Voxt's default with an ExtraBody that disables it), the
	// request keeps them instead of raising thinking to this level.
	Cap bool
}

// thinksOff says whether p's own settings for model turn thinking off or
// keep it below low. The user's ExtraBody goes into every body last, so
// where it turns thinking off that holds whatever the mode; the preset's
// own ExtraBody counts only in Voxt's default mode, which sends it.
func thinksOff(p Preset, model string) bool {
	if extraThinksOff(p.Generation.ExtraBody) {
		return true
	}
	switch p.Generation.Thinking.Mode {
	case ThinkOff:
		return true
	case ThinkEffort:
		if p.ID == "xai" && XAIEfforts(model) != nil {
			return !xaiThinks(model, p.Generation.Thinking)
		}
		e := p.Generation.Thinking.Effort
		return e == "none" || e == "minimal"
	case ThinkDefault:
		if p.ID == "gemini" {
			e := GeminiThinking(model).MinEffort
			return e == "none" || e == "minimal"
		}
		return extraThinksOff(p.ExtraBody)
	}
	return false
}

// extraThinksOff says whether an ExtraBody turns thinking off or keeps it
// minimal.
func extraThinksOff(extra map[string]any) bool {
	if t, _ := extra["thinking"].(map[string]any); t["type"] == "disabled" {
		return true
	}
	if e, _ := extra["reasoning_effort"].(string); e == "none" || e == "minimal" {
		return true
	}
	if tc := geminiThinkingConfig(extra); tc != nil {
		if lvl, _ := tc["thinking_level"].(string); strings.EqualFold(lvl, "minimal") {
			return true
		}
		switch b := tc["thinking_budget"].(type) {
		case int:
			if b == 0 {
				return true
			}
		case float64:
			if b == 0 {
				return true
			}
		}
	}
	on, ok := extra["enable_thinking"].(bool)
	return ok && !on
}

// Thinking modes and response formats.
const (
	// ThinkDefault is Voxt's: the preset's ExtraBody, which turns thinking
	// off where a service lets it, for answers without the wait.
	ThinkDefault = ""
	ThinkOff     = "off"
	ThinkOn      = "on"
	ThinkEffort  = "effort"
	ThinkBudget  = "budget"

	ResponseJSON       = "json"
	ResponseJSONSchema = "jsonSchema"
)

// applyGeneration writes p's Generation over the body b of a request to
// model, as Voxt 1.x wrote its settings for an OpenAI-compatible API.
func applyGeneration(b map[string]any, p Preset, model string, stream bool) {
	applyGenerationWith(b, p, model, stream, true)
}

func applyGenerationWith(b map[string]any, p Preset, model string, stream, thinking bool) {
	g := p.Generation
	if g.MaxOutputTokens != nil {
		f := p.MaxTokensField
		if f == "" {
			f = "max_tokens"
		}
		b[f] = max(1, *g.MaxOutputTokens)
	}
	float := func(key string, v *float64) {
		if v != nil {
			b[key] = *v
		}
	}
	float("temperature", g.Temperature)
	float("top_p", g.TopP)
	if g.TopK != nil {
		b["top_k"] = *g.TopK
	}
	float("min_p", g.MinP)
	if g.Seed != nil {
		b["seed"] = *g.Seed
	}
	if len(g.Stop) > 0 {
		b["stop"] = g.Stop
	}
	if p.ID != "stepfun" { // StepFun refuses it
		float("presence_penalty", g.PresencePenalty)
	}
	float("frequency_penalty", g.FrequencyPenalty)
	float("repetition_penalty", g.RepetitionPenalty)
	if g.Logprobs {
		b["logprobs"] = true
		if g.TopLogprobs != nil {
			b["top_logprobs"] = *g.TopLogprobs
		}
	}
	// A feature that asks for JSON has set the format already.
	if _, set := b["response_format"]; !set {
		switch {
		case g.ResponseFormat == ResponseJSONSchema && len(g.JSONSchema) > 0:
			b["response_format"] = map[string]any{"type": "json_schema", "json_schema": map[string]any{"name": "result", "schema": g.JSONSchema}}
		case g.ResponseFormat != "":
			b["response_format"] = map[string]any{"type": "json_object"}
		}
	}
	if thinking {
		applyThinking(b, p.ID, model, g.Thinking)
	}
	if g.Verbosity != "" {
		b["verbosity"] = g.Verbosity
	}
	if g.KeepAlive != "" {
		b["keep_alive"] = g.KeepAlive
	}
	if stream && g.IncludeUsage != nil && !*g.IncludeUsage {
		delete(b, "stream_options")
	}
	if p.ID == "gemini" {
		geminiClearThinkingConflict(b, g.ExtraBody)
	}
	mergePatch(b, g.ExtraBody)
}

// mergePatch applies patch to doc as a JSON merge patch (RFC 7386): an
// object merges into a copy of the object doc holds under its key (the
// preset's are shared), null removes the key, any other value replaces it.
func mergePatch(doc, patch map[string]any) {
	for k, v := range patch {
		switch v := v.(type) {
		case nil:
			delete(doc, k)
		case map[string]any:
			sub, _ := doc[k].(map[string]any)
			sub = maps.Clone(sub)
			if sub == nil {
				sub = map[string]any{}
			}
			mergePatch(sub, v)
			doc[k] = sub
		default:
			doc[k] = v
		}
	}
}

// applyThinking writes t in the fields service id reads (Voxt 1.x's
// mapping; a mode a service has no field for sends nothing).
func applyThinking(b map[string]any, id, model string, t Thinking) {
	enabled := func(budget int) map[string]any {
		m := map[string]any{"type": "enabled"}
		if budget > 0 {
			m["budget_tokens"] = budget
		}
		return m
	}
	disabled := map[string]any{"type": "disabled"}
	effort := func() {
		if t.Mode == ThinkEffort && t.Effort != "" {
			b["reasoning_effort"] = t.Effort
		}
	}
	if IsCustom(id) {
		id = Custom
	}
	switch id {
	case "openai", Custom:
		effort()
	case "xai":
		t.Effort = XAIEffort(model, t.Effort)
		effort()
	case "openrouter":
		r := map[string]any{"exclude": !t.ExposeReasoning}
		switch t.Mode {
		case ThinkEffort:
			if t.Effort != "" {
				r["effort"] = t.Effort
			}
		case ThinkBudget:
			if t.Budget > 0 {
				r["max_tokens"] = t.Budget
			}
		case ThinkOff:
			r["enabled"] = false
		case ThinkOn:
			r["enabled"] = true
		}
		b["reasoning"] = r
	case "deepseek":
		switch t.Mode {
		case ThinkOff:
			b["thinking"] = disabled
		case ThinkOn, ThinkBudget: // DeepSeek has no budget: thinking on
			b["thinking"] = enabled(0)
		}
		effort()
	case "zhipu", "volcengine", "moonshot":
		switch t.Mode {
		case ThinkOff:
			b["thinking"] = disabled
		case ThinkOn:
			b["thinking"] = enabled(0)
		case ThinkBudget:
			b["thinking"] = enabled(t.Budget)
		}
		effort()
	case "dashscope":
		switch t.Mode {
		case ThinkOff:
			b["thinking"], b["enable_thinking"] = disabled, false
		case ThinkOn:
			b["thinking"], b["enable_thinking"] = enabled(0), true
		case ThinkBudget:
			b["enable_thinking"] = true
			if t.Budget > 0 {
				b["thinking_budget"] = t.Budget
			}
		}
		effort()
	case "mimo":
		switch t.Mode {
		case ThinkOff:
			b["thinking"] = disabled
		case ThinkOn:
			b["thinking"] = enabled(0)
		}
	case "stepfun":
		// Only step-3.5-flash-2603 takes an effort, low or high; StepFun has no thinking-off parameter.
		if strings.TrimSpace(strings.ToLower(model)) == "step-3.5-flash-2603" && (t.Effort == "low" || t.Effort == "high") {
			effort()
		}
	case "anthropic":
		switch t.Mode {
		case ThinkOff:
			b["thinking"] = disabled
		case ThinkBudget:
			b["thinking"] = enabled(t.Budget)
			if n, ok := b["max_tokens"].(int); ok && n <= t.Budget { // Voxt 1.x kept it above the budget
				b["max_tokens"] = t.Budget + 1
			}
		}
		claudeThinkingOff(b, model)
	case "gemini":
		switch t.Mode {
		case ThinkDefault:
			geminiDefaultEffort(b, model)
		case ThinkOff:
			if e := GeminiThinking(model).MinEffort; e != "" {
				b["reasoning_effort"] = e
			}
		case ThinkEffort:
			effort()
		case ThinkBudget:
			if t.Budget > 0 {
				b["extra_body"] = map[string]any{"google": map[string]any{"thinking_config": map[string]any{"thinking_budget": t.Budget}}}
			}
		}
	case "ollama":
		switch t.Mode {
		case ThinkOff:
			b["reasoning_effort"] = "none"
		case ThinkOn:
			b["reasoning_effort"] = "medium"
		case ThinkEffort:
			effort()
		}
	}
}

// hasThinkingField reports whether request body b carries any thinking or
// reasoning control field written by a preset ExtraBody or applyThinking.
func hasThinkingField(b map[string]any) bool {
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

// mentionsThinking reports whether a 400 error detail refers to a thinking
// or reasoning request parameter.
func mentionsThinking(detail string) bool {
	return strings.Contains(detail, "thinking") || strings.Contains(detail, "reasoning")
}

// sentEffort returns the thinking effort actually sent in request body
// sent: an explicit effort level (top-level or nested under reasoning),
// "off" when another field disabled thinking, or "" when none was sent.
func sentEffort(sent map[string]any) string {
	if e, _ := sent["reasoning_effort"].(string); e != "" {
		return e
	}
	if r, _ := sent["reasoning"].(map[string]any); r != nil {
		if e, _ := r["effort"].(string); e != "" {
			return e
		}
		if on, ok := r["enabled"].(bool); ok && !on {
			return ThinkOff
		}
	}
	if t, _ := sent["thinking"].(map[string]any); t != nil {
		if t["type"] == "disabled" || t["type"] == "between_tools" {
			return ThinkOff
		}
	}
	if on, ok := sent["enable_thinking"].(bool); ok && !on {
		return ThinkOff
	}
	return ""
}

// claudeThinkingOff rewrites thinking off (the preset's or ThinkOff) for
// the Claude models that refuse type disabled: Claude Sonnet 5.5 turns
// thinking off with between_tools, and Claude Opus 5.5 and the Fable and
// Mythos models always think, so they get no thinking field.
func claudeThinkingOff(b map[string]any, model string) {
	if t, _ := b["thinking"].(map[string]any); t["type"] != "disabled" {
		return
	}
	switch m := strings.ToLower(strings.TrimSpace(model)); {
	case strings.HasPrefix(m, "claude-sonnet-5-5"):
		b["thinking"] = map[string]any{"type": "between_tools"}
	case strings.HasPrefix(m, "claude-opus-5-5"), strings.HasPrefix(m, "claude-fable-"), strings.HasPrefix(m, "claude-mythos-"):
		delete(b, "thinking")
	}
}

// XAIEfforts lists the effort levels for xAI's Chat Completions models.
// An empty list means no effort control. For unknown models and aliases,
// nil keeps the existing pass-through behavior.
// https://docs.x.ai/developers/model-capabilities/text/reasoning
func XAIEfforts(model string) []string {
	switch strings.ToLower(strings.TrimSpace(model)) {
	case "grok-4.3":
		return []string{"none", "low", "medium"}
	case "grok-4.5":
		return []string{"low", "medium", "high"}
	case "grok-4.6", "grok-4.7":
		return []string{"low", "medium", "high", "xhigh"}
	case "grok-4-1-fast-non-reasoning":
		return []string{}
	}
	return nil
}

// XAIEffort fits a saved or per-request effort to the selected model.
// An unset value keeps the model's own default.
func XAIEffort(model, effort string) string {
	levels := XAIEfforts(model)
	if levels == nil || effort == "" || slices.Contains(levels, effort) {
		return effort
	}
	if len(levels) == 0 {
		return ""
	}
	switch effort {
	case "none", "minimal":
		return "low"
	case "high", "xhigh":
		return levels[len(levels)-1]
	}
	return ""
}

// Known reasoning models think by default. Only Grok 4.3 can opt out.
func xaiThinks(model string, t Thinking) bool {
	return len(XAIEfforts(model)) > 0 && (t.Mode != ThinkEffort || XAIEffort(model, t.Effort) != "none")
}

// GeminiThinkingCaps describes the thinking choices and lowest default
// reasoning_effort a Gemini model accepts on its OpenAI-compatible API.
type GeminiThinkingCaps struct {
	Modes     []string
	Efforts   []string
	MinEffort string
}

// GeminiThinking returns the thinking capabilities and lowest default
// reasoning_effort for model (empty resolves to the Gemini preset's default).
func GeminiThinking(model string) GeminiThinkingCaps {
	m := strings.TrimPrefix(strings.ToLower(strings.TrimSpace(model)), "models/")
	if m == "" {
		if p, ok := LookupPreset("gemini"); ok {
			m = strings.ToLower(strings.TrimSpace(p.DefaultModel))
		}
	}
	switch {
	case strings.HasPrefix(m, "gemini-2.5-pro"):
		return GeminiThinkingCaps{Modes: []string{ThinkDefault, ThinkEffort, ThinkBudget}, Efforts: []string{"low", "medium", "high"}, MinEffort: "low"}
	case strings.HasPrefix(m, "gemini-2.5-"):
		return GeminiThinkingCaps{Modes: []string{ThinkDefault, ThinkOff, ThinkEffort, ThinkBudget}, Efforts: []string{"low", "medium", "high"}, MinEffort: "none"}
	case strings.HasPrefix(m, "gemini-helium"), strings.HasPrefix(m, "gemini-4-helium"):
		return GeminiThinkingCaps{Modes: []string{ThinkDefault, ThinkEffort}, Efforts: []string{"minimal", "low", "medium", "high", "xhigh"}, MinEffort: "minimal"}
	case strings.HasPrefix(m, "gemini-4-neon"), strings.HasPrefix(m, "gemini-4-hydrogen"):
		return GeminiThinkingCaps{Modes: []string{ThinkDefault, ThinkEffort}, Efforts: []string{"low", "medium", "high", "xhigh"}, MinEffort: "low"}
	case strings.HasPrefix(m, "gemini-4"):
		return GeminiThinkingCaps{Modes: []string{ThinkDefault, ThinkEffort}, Efforts: []string{"low", "medium", "high"}, MinEffort: "low"}
	case strings.HasPrefix(m, "gemini-3.8-flash"), strings.HasPrefix(m, "gemini-3") && strings.Contains(m, "-pro"):
		return GeminiThinkingCaps{Modes: []string{ThinkDefault, ThinkEffort}, Efforts: []string{"low", "medium", "high"}, MinEffort: "low"}
	case strings.HasPrefix(m, "gemini-3"):
		return GeminiThinkingCaps{Modes: []string{ThinkDefault, ThinkEffort}, Efforts: []string{"minimal", "low", "medium", "high"}, MinEffort: "minimal"}
	case strings.HasPrefix(m, "gemini-2.0"), strings.HasPrefix(m, "gemini-1."), strings.HasPrefix(m, "gemma-"):
		return GeminiThinkingCaps{}
	default:
		return GeminiThinkingCaps{Modes: []string{ThinkDefault, ThinkEffort}, Efforts: []string{"minimal", "low", "medium", "high", "xhigh"}}
	}
}

// geminiDefaultEffort rewrites the preset's default reasoning_effort for
// model, leaving it absent when relax dropped the preset's ExtraBody.
func geminiDefaultEffort(b map[string]any, model string) {
	if _, ok := b["reasoning_effort"]; !ok {
		return
	}
	if effort := GeminiThinking(model).MinEffort; effort != "" {
		b["reasoning_effort"] = effort
	} else {
		delete(b, "reasoning_effort")
	}
}

func geminiThinkingConfig(m map[string]any) map[string]any {
	eb, _ := m["extra_body"].(map[string]any)
	g, _ := eb["google"].(map[string]any)
	tc, _ := g["thinking_config"].(map[string]any)
	return tc
}

// geminiClearThinkingConflict drops the generated Gemini thinking field when
// the user's ExtraBody sets the mutually exclusive parameter
// (reasoning_effort vs extra_body.google.thinking_config), avoiding a 400.
func geminiClearThinkingConflict(b, extra map[string]any) {
	if len(extra) == 0 {
		return
	}
	hasEffort := extra["reasoning_effort"] != nil
	tc := geminiThinkingConfig(extra)
	hasConfig := tc != nil && (tc["thinking_level"] != nil || tc["thinking_budget"] != nil)
	if hasConfig && !hasEffort {
		delete(b, "reasoning_effort")
	}
	if hasEffort && !hasConfig && geminiThinkingConfig(b) != nil {
		delete(b, "extra_body")
	}
}
