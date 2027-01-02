package voxtcore

import (
	"cmp"
	"net/url"
	"strings"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/asr/aliyun"
	"github.com/sgl-project/sglang-omni/Voxt/internal/asr/doubao"
	"github.com/sgl-project/sglang-omni/Voxt/internal/asr/gemini"
	"github.com/sgl-project/sglang-omni/Voxt/internal/asr/mimo"
	"github.com/sgl-project/sglang-omni/Voxt/internal/asr/muse"
	"github.com/sgl-project/sglang-omni/Voxt/internal/asr/openai"
	"github.com/sgl-project/sglang-omni/Voxt/internal/asr/soniox"
	"github.com/sgl-project/sglang-omni/Voxt/internal/core"
	"github.com/sgl-project/sglang-omni/Voxt/internal/providers"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

const (
	apiKeyPlaceholder  = "${API_KEY}"
	planMaxPromptBytes = 800
	planMaxTermsBytes  = 1024
)

var noSpeechSubstrings = []string{
	"no speech", "no valid audio", "no valid fragment",
	"speech not detected", "no speech detected", "no voice detected", "speech not found",
}

// ASRPlanRequest asks the Go core to compile a secret-free execution plan for
// a remote speech service so the zero-Go iOS Keyboard Extension can invoke it
// directly via URLSession / URLSessionWebSocketTask.
type ASRPlanRequest struct {
	Preset          string   `json:"preset,omitempty"`
	Endpoint        string   `json:"endpoint,omitempty"`
	Model           string   `json:"model,omitempty"`
	AppID           string   `json:"appID,omitempty"`
	Language        string   `json:"language,omitempty"`
	LanguageHints   []string `json:"languageHints,omitempty"`
	Prompt          string   `json:"prompt,omitempty"`
	Terms           []Term   `json:"terms,omitempty"`
	SpeechTransport string   `json:"speechTransport,omitempty"`
	LiveStreaming   *bool    `json:"liveStreaming,omitempty"`
	// Key is accepted for request-shape compatibility but NEVER copied into the plan.
	Key string `json:"key,omitempty"`
}

// ASRContext holds structured speech-biasing context (e.g. Soniox context.terms + text).
type ASRContext struct {
	Terms []string `json:"terms,omitempty"`
	Text  string   `json:"text,omitempty"`
}

// ResolvedASRPlan is a deterministic, secret-free (< 3 KB JSON) wire plan
// compiled from Go's declarative speech presets and provider routing rules.
type ResolvedASRPlan struct {
	Preset              string            `json:"preset"`
	Model               string            `json:"model"`
	AsyncModel          string            `json:"asyncModel,omitempty"`
	Transport           string            `json:"transport"`
	Stream              bool              `json:"stream"`
	ResponseStream      bool              `json:"responseStream,omitempty"`
	SupportedTransports []string          `json:"supportedTransports,omitempty"`
	ResolvedTransport   string            `json:"resolvedTransport,omitempty"`
	Endpoint            string            `json:"endpoint"`
	RestBaseURL         string            `json:"restBaseURL,omitempty"`
	RealtimeURL         string            `json:"realtimeURL,omitempty"`
	Headers             map[string]string `json:"headers,omitempty"`
	FormFields          map[string]string `json:"formFields,omitempty"`
	Basic               bool              `json:"basic,omitempty"`
	LanguageHeader      string            `json:"languageHeader,omitempty"`
	LanguageHints       []string          `json:"languageHints,omitempty"`
	Prompt              string            `json:"prompt,omitempty"`
	Context             *ASRContext       `json:"context,omitempty"`
	ASROptions          map[string]any    `json:"asrOptions,omitempty"`
	PostStripRegex      string            `json:"postStripRegex,omitempty"`
	SilenceSubstrings   []string          `json:"silenceSubstrings,omitempty"`
	SupportsContext     bool              `json:"supportsContext"`
	BatchCodec          string            `json:"batchCodec"`
	MaxPromptBytes      int               `json:"maxPromptBytes,omitempty"`
	KeyOptional         bool              `json:"keyOptional,omitempty"`
}

// ResolveASRPlan compiles req into a deterministic, secret-free ResolvedASRPlan.
func ResolveASRPlan(req ASRPlanRequest) (ResolvedASRPlan, error) {
	presetID := strings.TrimSpace(req.Preset)
	if presetID == "" {
		return ResolvedASRPlan{}, asr.Errorf("", asr.KindConfig, "speech service is required")
	}
	pr, ok := providers.LookupSpeech(presetID)
	if !ok {
		return ResolvedASRPlan{}, asr.Errorf(presetID, asr.KindConfig, "unknown speech service %q", presetID)
	}
	model := strings.TrimSpace(req.Model)
	if model == "" {
		model = pr.Model
	}
	plan := ResolvedASRPlan{
		Preset:          pr.ID,
		Model:           model,
		SupportsContext: pr.SupportsContext,
		BatchCodec:      pr.BatchCodec,
		MaxPromptBytes:  pr.MaxPromptBytes,
		KeyOptional:     pr.KeyOptional,
	}
	rawEP := strings.TrimSpace(req.Endpoint)
	sp := settings.Provider{ID: pr.ID, Endpoint: rawEP, Model: model, SpeechTransport: req.SpeechTransport}
	liveEnabled := req.LiveStreaming == nil || *req.LiveStreaming
	plan.SupportedTransports = providers.SpeechTransports(sp)
	plan.ResolvedTransport = providers.ResolveSpeechTransport(sp, liveEnabled)
	switch pr.ID {
	case soniox.ID:
		return resolveSonioxPlan(plan, pr, rawEP, req)
	case aliyun.ID:
		return resolveAliyunPlan(plan, rawEP, req)
	case doubao.ID:
		return resolveDoubaoPlan(plan, pr, rawEP, req)
	case mimo.ID:
		return resolveMiMoPlan(plan, rawEP, req)
	case gemini.ID:
		return resolveGeminiPlan(plan, rawEP, req)
	case muse.ID:
		return resolveMusePlan(plan, rawEP, req)
	default:
		return resolveOpenAICompatPlan(plan, pr, rawEP, req)
	}
}

func resolveSonioxPlan(plan ResolvedASRPlan, pr providers.Speech, rawEP string, req ASRPlanRequest) (ResolvedASRPlan, error) {
	ep := rawEP
	if ep == "" {
		ep = soniox.DefaultEndpoint
	}
	u, err := asr.CheckEndpoint(soniox.ID, ep, "wss")
	if err != nil {
		return ResolvedASRPlan{}, err
	}
	plan.Transport, plan.Stream, plan.Endpoint = "ws_soniox", plan.ResolvedTransport != providers.SpeechTransportBatch, u.String()
	plan.RestBaseURL = sonioxRestBaseURL(u, pr.RESTEndpoint)
	plan.AsyncModel = sonioxAsyncModel(plan.Model)
	plan.Headers = map[string]string{"Authorization": "Bearer " + apiKeyPlaceholder}
	plan.LanguageHints = resolveSonioxLangs(req.Language, req.LanguageHints)
	plan.Context = buildBoundedContext(req.Terms, req.Prompt)
	return plan, nil
}

func resolveAliyunPlan(plan ResolvedASRPlan, rawEP string, req ASRPlanRequest) (ResolvedASRPlan, error) {
	if aliyun.IsHTTPChatModel(plan.Model) {
		u, err := asr.CheckEndpoint(aliyun.ID, aliyun.ChatCompletionsEndpoint(rawEP), "https")
		if err != nil {
			return ResolvedASRPlan{}, err
		}
		plan.Transport, plan.Stream, plan.Endpoint = "http_chat_audio", false, u.String()
		plan.Headers = map[string]string{
			"Authorization": "Bearer " + apiKeyPlaceholder,
			"Content-Type":  "application/json",
			"Accept":        "application/json, text/plain",
		}
		opts := map[string]any{"enable_itn": true}
		if lang := openai.ISOLanguage(req.Language); lang != "" {
			opts["language"] = lang
		}
		plan.ASROptions = opts
		plan.Prompt = openai.Prompt(req.Prompt, termStrings(req.Terms))
		return plan, nil
	}
	u, err := asr.CheckEndpoint(aliyun.ID, aliyun.Endpoint(rawEP, plan.Model), "wss")
	if err != nil {
		return ResolvedASRPlan{}, err
	}
	plan.Stream, plan.Endpoint, plan.Transport = true, u.String(), "ws_aliyun_inference"
	if aliyun.ProtocolFor(plan.Model) == aliyun.Realtime {
		plan.Transport = "ws_aliyun_realtime"
	}
	plan.Headers = map[string]string{"Authorization": "Bearer " + apiKeyPlaceholder}
	plan.LanguageHints = resolveSonioxLangs(req.Language, req.LanguageHints)
	plan.Context = buildBoundedContext(req.Terms, req.Prompt)
	return plan, nil
}

func resolveDoubaoPlan(plan ResolvedASRPlan, pr providers.Speech, rawEP string, req ASRPlanRequest) (ResolvedASRPlan, error) {
	headers := map[string]string{"X-Api-Resource-Id": plan.Model}
	if appID := strings.TrimSpace(req.AppID); appID != "" {
		headers["X-Api-App-Key"], headers["X-Api-Access-Key"] = appID, apiKeyPlaceholder
	} else {
		headers["X-Api-Key"] = apiKeyPlaceholder
	}
	plan.Headers = headers
	plan.Context = buildBoundedContext(req.Terms, req.Prompt)
	ep := rawEP
	if !pr.Streams(plan.Model) {
		if ep == "" {
			ep = doubao.FlashEndpoint
		}
		u, err := asr.CheckEndpoint(doubao.ID, ep, "https")
		if err != nil {
			return ResolvedASRPlan{}, err
		}
		plan.Transport, plan.Stream, plan.Endpoint = "http_doubao_flash", false, u.String()
		return plan, nil
	}
	if ep == "" {
		ep = doubao.DefaultEndpoint
		if plan.Model == doubao.ModelV1 {
			ep = doubao.DuplexEndpoint
		}
	}
	u, err := asr.CheckEndpoint(doubao.ID, ep, "wss")
	if err != nil {
		return ResolvedASRPlan{}, err
	}
	plan.Transport, plan.Stream, plan.Endpoint = "ws_doubao", true, u.String()
	return plan, nil
}

func resolveMiMoPlan(plan ResolvedASRPlan, rawEP string, req ASRPlanRequest) (ResolvedASRPlan, error) {
	ep := strings.TrimRight(rawEP, "/")
	switch {
	case ep == "":
		ep = mimo.DefaultEndpoint
	case !strings.HasSuffix(ep, "/chat/completions"):
		ep += "/chat/completions"
	}
	u, err := asr.CheckEndpoint(mimo.ID, ep, "https")
	if err != nil {
		return ResolvedASRPlan{}, err
	}
	lang := openai.ISOLanguage(req.Language)
	if lang != "zh" && lang != "en" {
		lang = "auto"
	}
	plan.Transport, plan.Stream, plan.Endpoint = "http_chat_audio", false, u.String()
	plan.Headers = map[string]string{
		"Authorization": "Bearer " + apiKeyPlaceholder,
		"Content-Type":  "application/json",
		"Accept":        "application/json",
	}
	plan.ASROptions = map[string]any{"language": lang}
	return plan, nil
}

func resolveGeminiPlan(plan ResolvedASRPlan, rawEP string, req ASRPlanRequest) (ResolvedASRPlan, error) {
	ep := rawEP
	if ep == "" {
		ep = gemini.DefaultEndpoint
	}
	u, err := asr.CheckEndpoint(gemini.ID, ep, "wss")
	if err != nil {
		return ResolvedASRPlan{}, err
	}
	plan.Model = strings.TrimPrefix(plan.Model, "models/")
	plan.Transport, plan.Stream, plan.Endpoint = "ws_gemini", true, u.String()
	plan.Headers = map[string]string{"x-goog-api-key": apiKeyPlaceholder}
	if ctx := buildBoundedContext(req.Terms, ""); ctx != nil && len(ctx.Terms) > 0 {
		plan.Context = ctx
	}
	return plan, nil
}

func resolveMusePlan(plan ResolvedASRPlan, rawEP string, req ASRPlanRequest) (ResolvedASRPlan, error) {
	u, err := asr.CheckEndpoint(muse.ID, cmp.Or(rawEP, muse.DefaultEndpoint), "wss")
	if err != nil {
		return ResolvedASRPlan{}, err
	}
	plan.Transport, plan.Stream, plan.Endpoint = "ws_muse", true, u.String()
	plan.Headers = map[string]string{"Authorization": "Bearer " + apiKeyPlaceholder}
	plan.Context = buildBoundedContext(req.Terms, "")
	return plan, nil
}

func resolveOpenAICompatPlan(plan ResolvedASRPlan, pr providers.Speech, rawEP string, req ASRPlanRequest) (ResolvedASRPlan, error) {
	if pr.ID == providers.CustomASR {
		if rawEP == "" {
			return ResolvedASRPlan{}, asr.Errorf(pr.ID, asr.KindConfig, "API address is required")
		}
		if plan.Model == "" {
			return ResolvedASRPlan{}, asr.Errorf(pr.ID, asr.KindConfig, "model is required")
		}
	}
	if rawEP == "" {
		rawEP = pr.Endpoint
	}
	ep := openai.EndpointForModel(rawEP, plan.Model)
	u, err := asr.CheckEndpoint(pr.ID, ep, "https")
	if err != nil {
		return ResolvedASRPlan{}, err
	}
	plan.Endpoint, plan.Stream = u.String(), false
	plan.SilenceSubstrings = append([]string(nil), noSpeechSubstrings...)
	headers := map[string]string{"Accept": "application/json, text/plain"}
	if !(pr.KeyOptional && core.IsLoopback(u.Hostname())) {
		headers["Authorization"] = "Bearer " + apiKeyPlaceholder
	}
	if openai.IsMOSSDiarizeModel(plan.Model) {
		plan.PostStripRegex = openai.MOSSInlineTagPattern
	}
	if openai.IsChatCompletionsEndpoint(plan.Endpoint) {
		headers["Content-Type"] = "application/json"
		plan.Transport, plan.Headers, plan.Prompt = "http_chat_audio", headers, openai.Prompt(req.Prompt, termStrings(req.Terms))
		return plan, nil
	}
	plan.Transport, plan.Basic = "http_multipart", pr.Basic
	fields := map[string]string{"model": plan.Model}
	miniMax := openai.IsMiniMaxEndpoint(plan.Endpoint)
	if !pr.Basic {
		fields["response_format"] = "json"
		if !miniMax && plan.ResolvedTransport == providers.SpeechTransportSSE {
			plan.ResponseStream = true
			headers["Accept"] = "text/event-stream, application/json, text/plain"
			fields["stream"] = "true"
		}
	}
	isoLang := openai.ISOLanguage(req.Language)
	if miniMax {
		plan.LanguageHeader = "language"
		if isoLang != "" {
			headers["language"] = isoLang
		}
	} else if !pr.Basic && isoLang != "" {
		fields["language"] = isoLang
	}
	lowModel := strings.ToLower(plan.Model)
	mossHosted := openai.IsMOSSHostedTarget(plan.Endpoint, plan.Model)
	mossSelfHosted := !mossHosted && openai.IsMOSSDiarizeModel(plan.Model)
	if mossHosted {
		if kt := openai.MOSSKeytermsJSON(termStrings(req.Terms)); kt != "" {
			fields["keyterms"] = kt
		}
	} else if mossSelfHosted {
		if kt := openai.MOSSKeytermsJSON(termStrings(req.Terms)); kt != "" {
			fields["keyterms"] = kt
		}
		if p := openai.MOSSPrompt(req.Prompt); p != "" {
			plan.Prompt, fields["prompt"] = p, p
		}
	} else if !miniMax && !(strings.Contains(lowModel, "gpt-4o") && strings.Contains(lowModel, "diarize")) {
		if p := openai.Prompt(req.Prompt, termStrings(req.Terms)); p != "" {
			plan.Prompt, fields["prompt"] = p, p
		}
	}
	if plan.ResolvedTransport == providers.SpeechTransportWebSocket && pr.ID == openai.ID && !pr.Basic && openai.SupportsRealtime(plan.Endpoint, plan.Model) {
		plan.RealtimeURL = "wss://api.openai.com/v1/realtime?intent=transcription"
	}
	plan.Headers, plan.FormFields = headers, fields
	return plan, nil
}

func sonioxRestBaseURL(wsURL *url.URL, defaultREST string) string {
	host := strings.ToLower(wsURL.Hostname())
	if host != "" && host != "stt-rt.soniox.com" && host != "api.soniox.com" {
		scheme := "https"
		if strings.EqualFold(wsURL.Scheme, "ws") || strings.EqualFold(wsURL.Scheme, "http") {
			scheme = "http"
		}
		return scheme + "://" + wsURL.Host + "/v1"
	}
	if defaultREST != "" {
		return strings.TrimRight(defaultREST, "/")
	}
	return soniox.DefaultRESTEndpoint
}

func sonioxAsyncModel(model string) string {
	if strings.HasPrefix(model, "stt-rt-") {
		return "stt-async-" + strings.TrimPrefix(model, "stt-rt-")
	}
	return model
}

func resolveSonioxLangs(primary string, extra []string) []string {
	var out []string
	seen := map[string]bool{}
	add := func(raw string) {
		code := strings.ToLower(strings.TrimSpace(raw))
		if i := strings.IndexAny(code, "-_"); i > 0 {
			code = code[:i]
		}
		switch code {
		case "yue", "cmn", "wuu", "nan", "hak":
			code = "zh"
		}
		if len(code) != 2 || seen[code] {
			return
		}
		seen[code] = true
		out = append(out, code)
	}
	add(primary)
	for _, h := range extra {
		add(h)
	}
	return out
}

func termStrings(list []Term) []string {
	out := make([]string, 0, len(list))
	for _, t := range list {
		if s := strings.TrimSpace(t.Term); s != "" {
			out = append(out, s)
		}
	}
	return out
}

func buildBoundedContext(list []Term, prompt string) *ASRContext {
	var terms []string
	seen := map[string]bool{}
	usedBytes := 0
	for _, t := range list {
		s := strings.TrimSpace(t.Term)
		if s == "" || seen[s] {
			continue
		}
		if usedBytes+len(s)+4 > planMaxTermsBytes {
			break
		}
		seen[s] = true
		terms = append(terms, s)
		usedBytes += len(s) + 4
	}
	text := clipUTF8(strings.TrimSpace(prompt), planMaxPromptBytes)
	if len(terms) == 0 && text == "" {
		return nil
	}
	return &ASRContext{Terms: terms, Text: text}
}

func clipUTF8(s string, maxBytes int) string {
	if len(s) <= maxBytes {
		return s
	}
	cut := maxBytes
	for cut > 0 && s[cut]&0xC0 == 0x80 {
		cut--
	}
	return s[:cut]
}
