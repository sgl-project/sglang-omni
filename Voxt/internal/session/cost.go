package session

import (
	"math"
	"strings"
	"sync"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/core"
	"github.com/sgl-project/sglang-omni/Voxt/internal/llm"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

// Standard USD per million tokens (input, cached input, output).
// https://developers.openai.com/api/docs/pricing/
// https://ai.google.dev/gemini-api/docs/pricing
type tokenRates struct{ input, cached, output float64 }

func yuanRates(input, cached, output float64) tokenRates {
	return tokenRates{input * core.USDPerYuan, cached * core.USDPerYuan, output * core.USDPerYuan}
}

var languageRates = map[string]tokenRates{
	"openai/gpt-6.1-sol": {2, .1, 10},
	"openai/gpt-6-astra": {10, 1, 50},
	// https://platform.claude.com/docs/en/about-claude/pricing
	"anthropic/claude-haiku-5-5":  {.1, .01, .5},
	"anthropic/claude-sonnet-5-5": {2, .1, 10},
	"anthropic/claude-opus-5-5":   {4, .2, 20},
	"anthropic/claude-fable-5-2":  {8, .2, 40},
	// https://api-docs.deepseek.com/quick_start/pricing (peak rates)
	"deepseek/deepseek-flash":    {.3, .006, 1.2},
	"deepseek/deepseek-v4-flash": {.3, .006, 1.2},
	"deepseek/deepseek-v4-pro":   {1.32, .044, 3.96},
	// https://openrouter.ai/api/v1/models
	"deepseek/deepseek-chat-v3.1": {.25, .13, .95},
	// USD references for the matching model IDs in LiteLLM's public catalog:
	// https://github.com/BerriAI/litellm/blob/main/model_prices_and_context_window.json
	"deepseek/deepseek-chat":                                      {.28, .028, .42},
	"mistral/mistral-small-latest":                                {.15, .015, .6},
	"mistral/mistral-medium-latest":                               {1.5, .15, 7.5},
	"mistral/mistral-large-latest":                                {.7, .07, 2.1},
	"fireworks/accounts/fireworks/models/deepseek-v3p1":           {.56, .56, 1.68},
	"fireworks/accounts/fireworks/models/llama-v3p3-70b-instruct": {.9, .9, .9},
	"together/meta-llama/Llama-3.3-70B-Instruct-Turbo":            {1.04, 1.04, 1.04},
	"together/deepseek-ai/DeepSeek-V3":                            {1.25, 1.25, 1.25},
	// Legacy IDs use LiteLLM 1.81.0 when absent from the current catalog.
	// If no separate cache rate is published, use the input price.
	"groq/llama-3.1-8b-instant":       {.05, .05, .08},
	"groq/llama-3.3-70b-versatile":    {.59, .59, .79},
	"groq/qwen/qwen3-32b":             {.29, .29, .59},
	"xai/grok-4-1-fast-non-reasoning": {.2, .05, .5},
	"xai/grok-4-1-fast-reasoning":     {.2, .05, .5},
	"xai/grok-4":                      {3, 3, 15},
	"xai/grok-3-mini":                 {.3, .3, .5},
	// LiteLLM resolves kimi-latest to kimi-k3.
	"moonshot/kimi-latest":           {3, .30, 15},
	"moonshot/kimi-k3":               {3, .30, 15},
	"moonshot/kimi-k2.5":             {.6, .1, 3},
	"moonshot/kimi-k2-turbo-preview": {1.15, .15, 8},
	"moonshot/moonshot-v1-8k":        {.2, .2, 2},
	"moonshot/moonshot-v1-32k":       {1, 1, 3},
	"minimax/MiniMax-M2.5-Lightning": {.3, .03, 2.4},
	"dashscope/qwen-turbo-latest":    {.05, .05, .2},

	// Regional USD estimates from https://models.dev/api.json (December 2026).
	"volcengine/doubao-seed-translation-250915": {.17989, .17989, .53966},
	// https://docs.bigmodel.cn/cn/guide/start/pricing
	"zhipu/glm-4.5-air":   yuanRates(.8, .16, 6),
	"zhipu/glm-4.7":       yuanRates(3, .6, 14),
	"zhipu/glm-4.7-flash": {},
	"zhipu/glm-4-flash":   {}, // GLM-4-Flash-250414
	"zhipu/glm-5":         yuanRates(4, 1, 18),
	// https://platform.stepfun.com/docs/zh/guides/pricing/details
	"stepfun/step-3.5-flash":      yuanRates(.7, .14, 2.1),
	"stepfun/step-3.5-flash-2603": yuanRates(.7, .14, 2.1),
	// https://docs.volcengine.com/docs/ark/bytedance-seed-1-8
	"volcengine/doubao-seed-1-8-251228": yuanRates(.8, .16, 8),
	// https://www.volcengine.com/docs/82379/1544106
	"volcengine/doubao-seed-2-0-pro-260215":  yuanRates(3.2, 0.64, 16),
	"volcengine/doubao-seed-2-0-lite-260215": yuanRates(0.6, 0.12, 3.6),
	"volcengine/doubao-seed-2-0-mini-260215": yuanRates(0.2, 0.04, 2),
	// https://help.aliyun.com/zh/model-studio/model-pricing (Beijing)
	"dashscope/qwen-plus":       yuanRates(0.8, 0.16, 2),
	"dashscope/qwen-flash":      yuanRates(0.15, 0.03, 1.5),
	"dashscope/qwen-max-latest": yuanRates(2.4, 2.4, 9.6),
	// Regional USD estimates from models.dev.
	"minimax/MiniMax-M2.5": {.3137, .0314, 1.2549},
	"minimax/MiniMax-M2.1": {.3137, .0314, 1.2549},

	"siliconflow/deepseek-ai/DeepSeek-V3":   {.29889496, .0298895, 1.19557982},
	"siliconflow/Qwen/Qwen2.5-72B-Instruct": {.61721808, .61721808, .61721808},

	"openai/gpt-6-luna":            {.1, .01, .5},
	"openai/gpt-6.1-terra":         {1, .05, 5},
	"openai/gpt-6.2-sol":           {2, .1, 10},
	"openai/gpt-6.3-astra":         {8, .4, 40},
	"openai/gpt-4.1-mini":          {.4, .1, 1.6},
	"openai/gpt-4.1-nano":          {.1, .025, .4},
	"openai/gpt-4.1":               {2, .5, 8},
	"openai/gpt-4o-mini":           {.15, .075, .6},
	"openai/gpt-5-mini":            {.25, .025, 2},
	"openai/gpt-5.2":               {1.75, .175, 14},
	"gemini/gemini-2.5-flash":      {.3, .03, 2.5},
	"gemini/gemini-2.5-flash-lite": {.1, .01, .4},
	"gemini/gemini-2.5-pro":        {1.25, .125, 10},
}

// Bands are applied to the entire request, including cached input.
type contextBand struct {
	above int
	rate  tokenRates
}

var contextRates = map[string][]contextBand{
	"volcengine/doubao-seed-1-8-251228":      {{32000, yuanRates(1.2, .16, 16)}, {128000, yuanRates(2.4, .16, 24)}},
	"dashscope/qwen-flash":                   {{128000, yuanRates(0.6, 0.12, 6)}, {256000, yuanRates(1.2, 0.24, 12)}},
	"dashscope/qwen-plus":                    {{128000, yuanRates(2.4, 0.48, 20)}, {256000, yuanRates(4.8, 0.96, 48)}},
	"volcengine/doubao-seed-2-0-mini-260215": {{32000, yuanRates(0.4, 0.08, 4)}, {128000, yuanRates(0.8, 0.16, 8)}},
	"volcengine/doubao-seed-2-0-lite-260215": {{32000, yuanRates(0.9, 0.18, 5.4)}, {128000, yuanRates(1.8, 0.36, 10.8)}},
	"volcengine/doubao-seed-2-0-pro-260215":  {{32000, yuanRates(4.8, 0.96, 24)}, {128000, yuanRates(9.6, 1.92, 48)}},
	"anthropic/claude-haiku-5-5":             {{100000, tokenRates{.5, .05, 2.5}}},
	"gemini/gemini-2.5-pro":                  {{200000, tokenRates{2.5, .25, 15}}},
	"zhipu/glm-4.5-air":                      {{31999, yuanRates(1.2, .24, 8)}},
	"zhipu/glm-4.7":                          {{31999, yuanRates(4, .8, 16)}},
	"zhipu/glm-5":                            {{31999, yuanRates(6, 1.5, 22)}},
}

// Usage carries only the information needed to price a session or an extra call.
type Usage struct {
	// Costs use the speech configuration captured at recording time.
	SpeechSetup      settings.Provider
	SpeechUsage      asr.Usage
	LanguageMicros   int64
	ValueDeltaMicros int64
	MissingValue     bool
	MissingRate      bool
}

// HasUsage distinguishes failed calls with measurable costs from failures
// before a service was reached.
func (u Usage) HasUsage() bool {
	return u.SpeechSetup.ID != "" || u.LanguageMicros != 0 || u.ValueDeltaMicros != 0 || u.MissingValue || u.MissingRate
}

// Parallel clean-up pieces and live polish can finish concurrently.
type sessionCost struct {
	mu sync.Mutex
	Usage
	lateAt time.Time
}

func languageKey(provider, model string) string {
	if provider == "codex" {
		provider = "openai"
	}
	if provider == "openrouter" {
		provider, model, _ = strings.Cut(model, "/")
		if provider == "google" {
			provider = "gemini"
		}
	}
	// OpenAI often reports a dated snapshot for a requested alias.
	if provider == "openai" && len(model) > 11 && model[len(model)-11] == '-' {
		if _, err := time.Parse(time.DateOnly, model[len(model)-10:]); err == nil {
			model = model[:len(model)-11]
		}
	}
	key := provider + "/" + model
	if key == "dashscope/qwen-plus-latest" {
		key = "dashscope/qwen-plus"
	}
	return key
}

func referenceRate(resp llm.Response, at time.Time) (rate tokenRates, writeRate float64, known bool) {
	key := languageKey(resp.Provider, resp.Model)
	rate, known = languageRates[key]
	if !known && resp.RequestedModel != "" && resp.Provider != "openrouter" {
		key = languageKey(resp.Provider, resp.RequestedModel)
		rate, known = languageRates[key]
	}
	if !known {
		return tokenRates{}, 0, false
	}
	prompt := resp.Usage.PromptTokens
	for _, band := range contextRates[key] {
		if prompt > band.above {
			rate = band.rate
		}
	}
	switch {
	case key == "volcengine/doubao-seed-1-8-251228" && prompt <= 32000 && resp.Usage.CompletionTokens <= 200:
		rate = yuanRates(.8, .16, 2)
	case key == "zhipu/glm-4.7" && prompt < 32000 && resp.Usage.CompletionTokens < 200:
		rate = yuanRates(2, .4, 8)
	case key == "zhipu/glm-4.5-air" && prompt < 32000 && resp.Usage.CompletionTokens < 200:
		rate = yuanRates(.8, .16, 2)
	case strings.HasPrefix(key, "openai/gpt-6") && prompt > 272000:
		rate.input *= 2
		rate.cached *= 2
		rate.output *= 1.5
	case key == "deepseek/deepseek-flash" || key == "deepseek/deepseek-v4-flash" || key == "deepseek/deepseek-v4-pro":
		// Approximate the published UTC schedule, excluding holiday overrides.
		utc := at.UTC()
		h := utc.Hour()
		if utc.Weekday() == time.Saturday || utc.Weekday() == time.Sunday || !(h >= 1 && h < 4 || h >= 6 && h < 10) {
			rate.input /= 2
			rate.cached /= 2
			rate.output /= 2
		}
	}
	// Use standard short cache writes (Anthropic 5m, OpenAI GPT-6 30m).
	writeRate = rate.input
	if strings.HasPrefix(key, "anthropic/") || strings.HasPrefix(key, "openai/gpt-6") {
		writeRate *= 1.25
	}
	return rate, writeRate, true
}

// ChatUsage prices a response even if the client rejected its text. A
// failed request with neither a charge nor measured tokens adds nothing.
func ChatUsage(config settings.Settings, resp llm.Response, err error, at time.Time) (Usage, bool) {
	if len(resp.UsageByAttempt) == 0 {
		return attemptCost(config, resp, err, at)
	}
	var total Usage
	var metered bool
	for _, part := range resp.UsageByAttempt {
		attempt := llm.Response{Provider: part.Provider, Model: part.Model, RequestedModel: part.RequestedModel, Usage: part.Usage}
		if price, ok := attemptCost(config, attempt, err, at); ok {
			total.addLanguage(price)
			metered = true
		}
	}
	return total, metered
}

func attemptCost(config settings.Settings, resp llm.Response, err error, at time.Time) (Usage, bool) {
	u := resp.Usage
	if err != nil && u.ReportedUSD == nil && (u.Estimated || (u.PromptTokens <= 0 && u.CompletionTokens <= 0 && u.TotalTokens <= 0)) {
		return Usage{}, false
	}
	if resp.Provider != "" && llmOnThisMac(config, resp.Provider) {
		return Usage{}, false
	}
	rate, writeRate, known := referenceRate(resp, at)
	input := max(0, u.PromptTokens)
	cached := min(input, max(0, u.CachedTokens))
	writes := min(input-cached, max(0, u.CacheWriteTokens))
	priced := known && (input > 0 || u.CompletionTokens > 0)
	var value int64
	if priced {
		plain := input - cached - writes
		value = int64(math.Round(float64(plain)*rate.input + float64(cached)*rate.cached +
			float64(writes)*writeRate + float64(max(0, u.CompletionTokens))*rate.output))
	}
	spend := value
	hasSpend := priced
	switch {
	case resp.Provider == "codex":
		// ChatGPT plan usage has no separate per-token API charge.
		spend, hasSpend = 0, true
	case u.ReportedUSD != nil && *u.ReportedUSD >= 0 && *u.ReportedUSD < 1e6:
		spend, hasSpend = int64(math.Round(*u.ReportedUSD*1e6)), true
	}
	return Usage{LanguageMicros: spend, ValueDeltaMicros: value - spend, MissingRate: !hasSpend, MissingValue: !priced}, true
}

func (u *Usage) addLanguage(price Usage) {
	u.LanguageMicros += price.LanguageMicros
	u.ValueDeltaMicros += price.ValueDeltaMicros
	u.MissingRate = u.MissingRate || price.MissingRate
	u.MissingValue = u.MissingValue || price.MissingValue
}

func (r *run) recordChatCost(resp llm.Response, err error) {
	var at time.Time
	if r.m != nil && r.m.cfg.Now != nil {
		at = r.now()
	}
	price, ok := ChatUsage(r.settings, resp, err, at)
	if !ok {
		return
	}
	r.cost.mu.Lock()
	lateAt := r.cost.lateAt
	if lateAt.IsZero() {
		r.cost.addLanguage(price)
	}
	r.cost.mu.Unlock()
	if !lateAt.IsZero() {
		r.m.cfg.OnExtraUsage(lateAt, price)
	}
}

// Freeze the same amounts for Current and the publisher. A slow warm-up
// can finish later without delaying delivery or being counted twice.
func (r *run) finishUsage(s *Snapshot) {
	s.Usage = r.takeUsage(s.StartedAt, !s.Try && (s.State == Done || s.State == Failed))
}

func (r *run) takeUsage(at time.Time, completed bool) Usage {
	r.cost.mu.Lock()
	defer r.cost.mu.Unlock()
	if completed && r.m.cfg.OnExtraUsage != nil && r.settings.Privacy.KeepHistory {
		r.cost.lateAt = at
	}
	return r.cost.Usage
}

func (r *run) recordSpeech(id string, usage asr.Usage) {
	r.cost.mu.Lock()
	defer r.cost.mu.Unlock()
	r.cost.SpeechSetup, r.cost.SpeechUsage = r.speechSetup(id), usage
	if r.historyRetry {
		// History retries always upload the recording, even on dual-route services.
		r.cost.SpeechSetup.Stream = new(bool)
	}
}

// Save the route only after recognition, since a quiet rewrite may skip the upload.
func (r *run) speechSetup(id string) settings.Provider {
	for _, p := range r.settings.Providers.ASR {
		if p.ID == id {
			return settings.Provider{ID: p.ID, Model: p.Model, Endpoint: p.Endpoint, Stream: p.Stream}
		}
	}
	return settings.Provider{}
}
