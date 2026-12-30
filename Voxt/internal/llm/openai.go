package llm

import (
	"bufio"
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"io"
	"math"
	"net/http"
	"strings"
	"sync"
	"time"
)

// OpenAI is a remote language model over the OpenAI-compatible chat
// completions API (POST {base}/chat/completions), Auralink's transport:
// the services of presets.json and any server the user names. Preset.API
// switches it to OpenAI's Responses API (responses.go) or Anthropic's
// Messages API (messages.go).
type OpenAI struct {
	preset Preset
	key    string
	client *http.Client
	tokens TokenSource

	mu   sync.Mutex
	seen []string // the tokens used so far, to blank them out of errors
}

// NewOpenAI returns a backend for p (a resolved preset) with its API key
// ("" for none: a keyless server). client nil means http.DefaultClient.
func NewOpenAI(p Preset, key string, client *http.Client) *OpenAI {
	if client == nil {
		client = http.DefaultClient
	}
	return &OpenAI{preset: p, key: strings.TrimSpace(key), client: client}
}

func (o *OpenAI) Info() BackendInfo { return BackendInfo{ID: o.preset.ID} }

func supportsPredictedOutputs(presetID, baseURL, model string) bool {
	if strings.ToLower(strings.TrimSpace(presetID)) != "openai" && !strings.Contains(strings.ToLower(baseURL), "api.openai.com") {
		return false
	}
	m := strings.ToLower(strings.TrimSpace(model))
	return m == "gpt-4.1-mini" || m == "gpt-4.1" || m == "gpt-4.1-nano" || m == "gpt-4o" || m == "gpt-4o-mini"
}

type oaMessage struct {
	Role    string `json:"role"`
	Content any    `json:"content"` // a string, or parts with an image
}

type oaUsage struct {
	PromptCacheHitTokens int             `json:"prompt_cache_hit_tokens"`
	Cost                 json.RawMessage `json:"cost"`
	PromptTokens         int             `json:"prompt_tokens"`
	CompletionTokens     int             `json:"completion_tokens"`
	TotalTokens          int             `json:"total_tokens"`
	PromptDetails        *tokenDetails   `json:"prompt_tokens_details"`
}

// Both counts are subsets of the total input tokens.
type tokenDetails struct {
	CachedTokens     int `json:"cached_tokens"`
	CacheWriteTokens int `json:"cache_write_tokens"`
}

// A provider-specific cost object must not invalidate an otherwise usable answer.
func reportedUSD(raw json.RawMessage) *float64 {
	var usd *float64
	if len(raw) == 0 || json.Unmarshal(raw, &usd) != nil || usd == nil || *usd < 0 || *usd >= 1e6 {
		return nil
	}
	return usd
}

func (u *oaUsage) usage() Usage {
	if u == nil {
		return Usage{}
	}
	t := u.TotalTokens
	if t == 0 {
		t = u.PromptTokens + u.CompletionTokens
	}
	cached, writes := u.PromptCacheHitTokens, 0
	if u.PromptDetails != nil {
		cached = max(cached, u.PromptDetails.CachedTokens)
		writes = u.PromptDetails.CacheWriteTokens
	}
	return Usage{
		ReportedUSD: reportedUSD(u.Cost), TotalTokens: t,
		PromptTokens: u.PromptTokens, CompletionTokens: u.CompletionTokens,
		CachedTokens: cached, CacheWriteTokens: writes,
	}
}

func (o *OpenAI) body(req Request, model string, stream, streamUsage, extra bool) map[string]any {
	return o.bodyWith(req, model, stream, streamUsage, extra, true)
}

func (o *OpenAI) bodyWith(req Request, model string, stream, streamUsage, extra, thinking bool) map[string]any {
	msgs := req.Messages
	if req.Format == FormatJSON {
		msgs = withJSONInstruction(msgs, req.Schema, o.preset.JSONMode != JSONSchemaMode || req.Schema == nil)
	}
	oms := make([]oaMessage, len(msgs))
	last := -1
	for i, m := range msgs {
		oms[i] = oaMessage{Role: string(m.Role), Content: m.Content}
		if m.Role == User {
			last = i
		}
	}
	if len(req.Images) > 0 && last >= 0 {
		oms[last].Content = o.withImages(msgs[last].Content, req.Images, req.ImagesRequired)
	}
	p := o.preset
	switch t := req.Thinking; {
	case t != nil && t.Cap && thinksOff(p, model): // the preset's settings already think less
	case t != nil:
		p.Generation.Thinking.Mode, p.Generation.Thinking.Effort, p.Generation.Thinking.Budget = t.Mode, t.Effort, t.Budget
	case req.InputChars > 0 && req.InputChars < p.Generation.ThinkOffUnder:
		p.Generation.Thinking.Mode = ThinkDefault
	}
	b := map[string]any{}
	// A thinking mode the user chose replaces the preset's (ExtraBody).
	if extra && p.Generation.Thinking.Mode == ThinkDefault {
		for k, v := range p.ExtraBody {
			b[k] = v
		}
	}
	b["model"], b["messages"] = model, oms
	if req.Temperature != nil {
		b["temperature"] = *req.Temperature
	}
	if req.TopP != nil {
		b["top_p"] = *req.TopP
	}
	if req.MaxTokens > 0 {
		f := o.preset.MaxTokensField
		if f == "" {
			f = "max_tokens"
		}
		b[f] = req.MaxTokens
	}
	if len(req.Stop) > 0 {
		b["stop"] = req.Stop
	}
	if req.Seed != nil {
		b["seed"] = *req.Seed
	}
	if req.Format == FormatJSON {
		switch {
		case o.preset.JSONMode == JSONSchemaMode && req.Schema != nil:
			name := req.Schema.Name
			if name == "" {
				name = "result"
			}
			b["response_format"] = map[string]any{
				"type":        "json_schema",
				"json_schema": map[string]any{"name": name, "schema": req.Schema, "strict": false},
			}
		case o.preset.JSONMode == JSONSchemaMode, o.preset.JSONMode == JSONObjectMode:
			b["response_format"] = map[string]any{"type": "json_object"}
		}
	}
	if stream {
		b["stream"] = true
		if streamUsage {
			b["stream_options"] = map[string]any{"include_usage": true}
		}
	}
	applyGenerationWith(b, p, model, stream, thinking)
	capOutput(b, p, model, req, msgs, last)
	if pred := strings.TrimSpace(req.Prediction); pred != "" && req.Format == FormatText && !o.responsesAPI() && !o.messagesAPI() && supportsPredictedOutputs(o.preset.ID, o.preset.BaseURL, model) {
		b["prediction"] = map[string]any{"type": "content", "content": pred}
		// OpenAI Predicted Outputs rejects max_tokens / max_completion_tokens with HTTP 400.
		delete(b, "max_tokens")
		delete(b, "max_completion_tokens")
	}
	switch {
	case o.responsesAPI():
		b = responsesBody(b, o.preset.Generation.ExtraBody)
	case o.messagesAPI():
		b = messagesBody(b, o.preset.Generation.ExtraBody, o.preset.Generation.PromptCache)
	}
	if o.preset.SignIn {
		return bareBody(b)
	}
	return b
}

// Chat makes one attempt. It streams when the request does (OnDelta) or
// bounds its progress (FirstTokenTimeout, StallTimeout).
func (o *OpenAI) Chat(ctx context.Context, req Request) (Response, error) {
	out, err := o.chat(ctx, req)
	return out, o.scrub(err)
}

// scrub blanks the key out of err's details: a server may quote it in its
// error message, and session errors are kept in the history.
func (o *OpenAI) scrub(err error) error {
	var e *Error
	if !errors.As(err, &e) {
		return err
	}
	for k, v := range e.Params {
		for _, secret := range o.secrets() {
			v = strings.ReplaceAll(v, secret, "[key]")
		}
		e.Params[k] = v
	}
	return err
}

func (o *OpenAI) chat(ctx context.Context, req Request) (Response, error) {
	model := req.Model
	if model == "" {
		model = o.preset.DefaultModel
	}
	if model == "" {
		return Response{}, newErr(CodeConfig, "provider", o.preset.ID, "field", "model")
	}
	switch {
	case o.preset.SignIn && o.tokens == nil:
		return Response{}, newErr(CodeSignIn, "provider", o.preset.ID)
	case !o.preset.SignIn && o.key == "" && !o.preset.KeyOptional:
		return Response{}, newErr(CodeNoKey, "provider", o.preset.ID)
	}
	if ctx.Err() != nil {
		return Response{}, ctxErr(ctx, o.preset.ID, ctx.Err(), req.Timeout)
	}
	start := time.Now()
	stream := req.OnDelta != nil
	if o.preset.SignIn && !stream { // that service only streams
		stream, req.OnDelta = true, func(string) {}
	}
	streamUsage, extra, sampling, thinking := true, len(o.preset.ExtraBody) > 0, true, true
	url := o.preset.BaseURL + o.path()
	build := func() map[string]any {
		b := o.bodyWith(req, model, stream, streamUsage, extra, thinking)
		if !sampling { // after applyGeneration: its values and Extra Body win over the request's
			delete(b, "temperature")
			delete(b, "top_p")
		}
		return b
	}
	sent := build()
	imagesDropped := false
	resp, err := o.send(ctx, url, sent, model, req.Timeout)
	// Relax parameters a server rejects, once each: stream_options (older
	// compatible servers; usage then gets estimated), temperature / top_p
	// (reasoning models that only allow the default), thinking parameters
	// and the preset's ExtraBody (a model that cannot turn thinking off).
relax:
	for range 3 {
		var e *Error
		if !errors.As(err, &e) || e.Code != CodeBadRequest {
			break
		}
		detail := strings.ToLower(e.Params["detail"])
		switch {
		case stream && streamUsage && strings.Contains(detail, "stream_options"):
			streamUsage = false
		case (sent["temperature"] != nil || sent["top_p"] != nil) && (strings.Contains(detail, "temperature") || strings.Contains(detail, "top_p")):
			sampling = false
		case thinking && hasThinkingField(sent) && mentionsThinking(detail) &&
			(o.preset.Generation.Thinking.Mode != ThinkDefault || req.Thinking != nil || (extra && hasThinkingField(o.preset.ExtraBody))):
			thinking = false
			if extra && hasThinkingField(o.preset.ExtraBody) {
				extra = false
			}
		case extra && o.mentionsExtra(detail):
			extra = false
		case req.Images != nil && !req.ImagesRequired: // a model that takes no images
			req.Images, imagesDropped = nil, true
		default:
			break relax
		}
		sent = build()
		resp, err = o.send(ctx, url, sent, model, req.Timeout)
	}
	if err != nil {
		return Response{}, err
	}
	defer resp.Body.Close()
	var out Response
	if stream {
		n, _ := sent["n"].(int)
		jsonN, _ := sent["n"].(float64) // Extra Body numbers decode as float64.
		out, err = o.readStream(ctx, resp.Body, req.OnDelta, req.Timeout, n > 1 || jsonN > 1)
	} else {
		out, err = o.readOne(ctx, resp.Body, req.Timeout)
	}
	if err != nil && out.Usage == (Usage{}) {
		return Response{}, err
	}
	if out.Model == "" {
		out.Model = model
	}
	out.Provider = o.preset.ID
	out.RequestedModel = model
	if err != nil {
		out.Text = ""
		return out, err
	}
	out.Effort = sentEffort(sent)
	out.Latency = time.Since(start)
	out.ImagesDropped = imagesDropped
	if out.FinishReason == FinishFilter && out.Text == "" {
		return out, newErr(CodeFiltered, "provider", o.preset.ID)
	}
	return out, nil
}

// instructionOffset finds the spoken instruction after Rewrite's source
// wrappers, whose contents may themselves mention <instruction>.
func instructionOffset(text string) int {
	offset := 0
	for _, tag := range []string{"glossary", "selected_text", "typed_text"} {
		prefix := "<" + tag + ">\n"
		if !strings.HasPrefix(text[offset:], prefix) {
			continue
		}
		closing := "\n</" + tag + ">"
		end := strings.Index(text[offset+len(prefix):], closing)
		if end < 0 {
			return -1
		}
		offset += len(prefix) + end + len(closing)
		if strings.HasPrefix(text[offset:], "\n\n") {
			offset += 2
		}
	}
	if strings.HasPrefix(text[offset:], "<instruction>\n") {
		return offset
	}
	return -1
}

// withImages is text and JPEGs as one message's content parts, in the
// API's format. The box's own images go before the spoken instruction.
func (o *OpenAI) withImages(text string, jpegs [][]byte, beforeInstruction bool) []map[string]any {
	before, after := text, ""
	if beforeInstruction {
		if offset := instructionOffset(text); offset >= 0 {
			before, after = strings.TrimSuffix(text[:offset], "\n\n"), text[offset:]
		}
	}
	textType, imageType := "text", "image_url"
	if o.responsesAPI() {
		textType, imageType = "input_text", "input_image"
	}
	parts := make([]map[string]any, 0, len(jpegs)+2)
	if before != "" {
		parts = append(parts, map[string]any{"type": textType, "text": before})
	}
	for _, jpeg := range jpegs {
		if o.messagesAPI() {
			parts = append(parts, messagesImage(jpeg))
			continue
		}
		image := map[string]any{"type": imageType}
		if o.responsesAPI() {
			image["image_url"] = "data:image/jpeg;base64," + base64.StdEncoding.EncodeToString(jpeg)
		} else {
			image["image_url"] = map[string]any{"url": "data:image/jpeg;base64," + base64.StdEncoding.EncodeToString(jpeg)}
		}
		parts = append(parts, image)
	}
	if after != "" {
		parts = append(parts, map[string]any{"type": textType, "text": after})
	}
	return parts
}

// mentionsExtra reports whether a rejection names one of ExtraBody's keys
// (or thinking in general).
func (o *OpenAI) mentionsExtra(detail string) bool {
	if strings.Contains(detail, "thinking") || strings.Contains(detail, "reasoning") {
		return true
	}
	for k := range o.preset.ExtraBody {
		if strings.Contains(detail, strings.ToLower(k)) {
			return true
		}
	}
	return false
}

type oaChoice struct {
	Index   int `json:"index"`
	Message *struct {
		Content *string `json:"content"`
		Refusal *string `json:"refusal"`
	} `json:"message"`
	Delta *struct {
		Content *string `json:"content"`
		Refusal *string `json:"refusal"`
	} `json:"delta"`
	FinishReason *string `json:"finish_reason"`
}

type oaResponse struct {
	Model   string          `json:"model"`
	Choices []oaChoice      `json:"choices"`
	Usage   *oaUsage        `json:"usage"`
	Error   json.RawMessage `json:"error"`
}

func (o *OpenAI) readOne(ctx context.Context, body io.Reader, timeout time.Duration) (Response, error) {
	switch {
	case o.responsesAPI():
		return o.readResponse(ctx, body, timeout)
	case o.messagesAPI():
		return o.readMessage(ctx, body, timeout)
	}
	raw, err := io.ReadAll(io.LimitReader(body, maxBody))
	if err != nil {
		return Response{}, ctxErr(ctx, o.preset.ID, err, timeout)
	}
	var r oaResponse
	if err := json.Unmarshal(raw, &r); err != nil {
		e := newErr(CodeBadResponse, "provider", o.preset.ID, "detail", clip(string(o.hide(raw)), 200))
		e.Err = err
		return Response{}, e
	}
	out := Response{Model: r.Model, Usage: r.Usage.usage()}
	if len(r.Error) > 0 && string(r.Error) != "null" {
		return out, o.chatFailure(r)
	}
	if len(r.Choices) == 0 || r.Choices[0].Message == nil {
		return out, newErr(CodeBadResponse, "provider", o.preset.ID, "detail", "no choices")
	}
	c := r.Choices[0]
	if c.Message.Content != nil {
		out.Text = *c.Message.Content
	}
	if c.FinishReason != nil {
		out.FinishReason = normFinish(*c.FinishReason)
	}
	if out.Text == "" && c.Message.Refusal != nil && *c.Message.Refusal != "" {
		out.FinishReason = FinishFilter
	}
	return out, nil
}

func (o *OpenAI) readStream(ctx context.Context, body io.Reader, onDelta func(string), timeout time.Duration, multipleChoices bool) (Response, error) {
	switch {
	case o.responsesAPI():
		return o.readResponseStream(ctx, body, onDelta, timeout)
	case o.messagesAPI():
		return o.readMessagesStream(ctx, body, onDelta, timeout)
	}
	// A stream request can get a plain JSON error instead of SSE.
	reader := bufio.NewReader(body)
	for {
		first, err := reader.Peek(1)
		if err == io.EOF {
			break
		}
		if err != nil {
			return Response{}, ctxErr(ctx, o.preset.ID, err, timeout)
		}
		if first[0] == '{' {
			return o.readOne(ctx, reader, timeout)
		}
		if !strings.ContainsRune(" \t\r\n", rune(first[0])) {
			break
		}
		_, _ = reader.Discard(1) // Peek already buffered this byte.
	}
	var out Response
	var text strings.Builder
	var perr error
	done := false
	refused := false
	err := readSSE(reader, func(data string) bool {
		if data == "[DONE]" {
			done = true
			return false
		}
		var r oaResponse
		if err := json.Unmarshal([]byte(data), &r); err != nil {
			e := newErr(CodeBadResponse, "provider", o.preset.ID, "detail", clip(string(o.hide([]byte(data))), 200))
			e.Err = err
			perr = e
			return false
		}
		if r.Model != "" {
			out.Model = r.Model
		}
		if r.Usage != nil {
			out.Usage = r.Usage.usage()
		}
		if len(r.Error) > 0 && string(r.Error) != "null" {
			perr = o.chatFailure(r)
			return false
		}
		for _, c := range r.Choices {
			if multipleChoices && c.Index != 0 {
				continue
			}
			if c.Delta != nil && c.Delta.Refusal != nil && *c.Delta.Refusal != "" {
				refused = true
			}
			if c.Delta != nil && c.Delta.Content != nil && *c.Delta.Content != "" {
				text.WriteString(*c.Delta.Content)
				onDelta(*c.Delta.Content)
			}
			if c.FinishReason != nil && *c.FinishReason != "" {
				out.FinishReason = normFinish(*c.FinishReason)
			}
		}
		return true
	})
	if perr != nil {
		return out, perr
	}
	if err != nil {
		return out, ctxErr(ctx, o.preset.ID, err, timeout)
	}
	if ctx.Err() != nil {
		return out, ctxErr(ctx, o.preset.ID, ctx.Err(), timeout)
	}
	if !done && out.FinishReason == "" {
		// The stream ended without [DONE] or a finish reason: truncated.
		e := newErr(CodeNetwork, "provider", o.preset.ID, "detail", "stream ended early")
		e.Retryable = true
		return out, e
	}
	out.Text = text.String()
	if out.Text == "" && refused {
		out.FinishReason = FinishFilter
	}
	return out, nil
}

// capOutput sets the request's output limit: one token for a warm-up,
// else Generation.OutputPerInput times the input's tokens when that is
// below the limit already set.
func capOutput(b map[string]any, p Preset, model string, req Request, msgs []Message, last int) {
	f := p.MaxTokensField
	if f == "" {
		f = "max_tokens"
	}
	if req.warmUp {
		b[f] = 1
		return
	}
	r := p.Generation.OutputPerInput
	if r <= 0 || last < 0 || req.Skill != SkillTranscribeEnhance && req.Skill != SkillTranslateText || thinks(p, model, req) {
		return // a rewrite's answer outgrows its instruction; thinking counts in the output
	}
	limit := max(minOutputTokens, int(math.Ceil(r*float64(EstimateTokens(msgs[last].Content)))))
	if cur, ok := b[f].(int); !ok || limit < cur {
		b[f] = limit
	}
}

// thinks says whether req's model thinks before it answers: the request's
// Thinking where it applies, else the service's.
func thinks(p Preset, model string, req Request) bool {
	t := p.Generation.Thinking
	if req.Thinking != nil && !(req.Thinking.Cap && thinksOff(p, model)) {
		t = *req.Thinking
	}
	switch t.Mode {
	case ThinkOn, ThinkBudget:
		return true
	case ThinkEffort:
		return t.Effort != "none" && t.Effort != "minimal"
	case ThinkDefault:
		if p.ID == "gemini" {
			e := GeminiThinking(model).MinEffort
			return e != "" && e != "none" && e != "minimal"
		}
	}
	return false
}

// Prefill sends req for one output token when the service's warm-up is
// on (Generation.WarmUp): the service reads the prompt into its cache, and
// a chat starting the same way reads it from there. Off, it sends nothing.
func (o *OpenAI) Prefill(ctx context.Context, req Request) (Response, error) {
	if !o.preset.Generation.WarmUp {
		return Response{}, nil
	}
	req.warmUp, req.OnDelta = true, nil
	return o.Chat(ctx, req)
}

// CanPrefill: whether Prefill sends anything (llm.PrefillCapability).
func (o *OpenAI) CanPrefill() bool { return o.preset.Generation.WarmUp }
