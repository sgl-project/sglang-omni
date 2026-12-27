// Package openai is the OpenAI-compatible file transcriber: one
// multipart upload to …/audio/transcriptions after the recording stops.
// OpenAI itself, and the services that speak its API (StepFun, Zhipu's
// GLM-ASR) with their endpoint and model. The ASR prompt goes in the
// "prompt" field, with the dictionary's terms folded into it.
package openai

import (
	"bytes"
	"cmp"
	"context"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"io"
	"mime/multipart"
	"net/http"
	"net/textproto"
	"net/url"
	"strings"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/core"
)

const (
	// ID is the provider's preset id.
	ID = "openai"
	// DefaultEndpoint and DefaultModel are OpenAI's.
	DefaultEndpoint = "https://api.openai.com/v1/audio/transcriptions"
	DefaultModel    = "gpt-4o-mini-transcribe"
	// MaxBytes is OpenAI's upload limit (25 MB).
	MaxBytes  = 25 << 20
	maxPrompt = 800 // Whisper reads its last 224 tokens only.
)

// Models are the models offered in the model menu (any id may be typed).
var Models = []string{"gpt-4o-mini-transcribe", "gpt-4o-transcribe", "whisper-1"}

// Client is a configured transcriber. Goroutine-safe.
type Client struct {
	endpoint, model, key string
	http                 *http.Client
	// Basic sends file, model and prompt only (Zhipu GLM-ASR).
	Basic bool
	// ResponseStream sends `stream=true` and parses SSE events on HTTP multipart transcription.
	ResponseStream   bool
	Sleep            func(time.Duration)
	realtimeEndpoint string // test override for the Realtime WebSocket URL
}

var (
	_ asr.FileTranscriber = (*Client)(nil)
	_ asr.Streamer        = (*Client)(nil)
)

// New checks cfg and returns a client. Explicit endpoints are preserved; API
// roots get /audio/transcriptions (or /chat/completions, /speech_to_text).
func New(cfg asr.Config) (*Client, error) {
	key, model := strings.TrimSpace(cfg.Key), strings.TrimSpace(cfg.Model)
	if model == "" {
		model = DefaultModel
	}
	ep := EndpointForModel(cfg.Endpoint, model)
	u, err := asr.CheckEndpoint(ID, ep, "https")
	if err != nil {
		return nil, err
	}
	if key == "" && !core.IsLoopback(u.Hostname()) {
		return nil, asr.Errorf(ID, asr.KindConfig, "no API key")
	}
	client := cfg.HTTPClient
	if client == nil {
		client = http.DefaultClient
	}
	return &Client{endpoint: ep, model: model, key: key, http: client, Sleep: time.Sleep}, nil
}

// Endpoint resolves raw with the default model.
func Endpoint(raw string) string { return EndpointForModel(raw, "") }

// EndpointForModel resolves raw for model, preserving explicit paths.
func EndpointForModel(raw, model string) string {
	ep := strings.TrimSpace(raw)
	if ep == "" {
		return DefaultEndpoint
	}
	base, query, _ := strings.Cut(ep, "?")
	base = strings.TrimRight(base, "/")
	low := strings.ToLower(base)
	explicit := strings.Contains(low, "/audio/") || strings.HasSuffix(low, "/speech_to_text") ||
		strings.HasSuffix(low, "/chat/completions") || strings.HasSuffix(low, "/transcriptions") || strings.HasSuffix(low, "/asr")
	if !explicit {
		switch {
		case isChatAudioModel(model):
			base += "/chat/completions"
		case isMiniMaxTarget(base, model):
			base += "/speech_to_text"
		default:
			base += "/audio/transcriptions"
		}
	}
	if query != "" {
		return base + "?" + query
	}
	return base
}

func urlPathLower(raw string) string {
	if u, err := url.Parse(raw); err == nil {
		return strings.ToLower(strings.TrimRight(u.Path, "/"))
	}
	return strings.ToLower(strings.TrimRight(raw, "/"))
}

func isMiniMaxTarget(baseURL, model string) bool {
	if u, err := url.Parse(baseURL); err == nil && strings.Contains(strings.ToLower(u.Hostname()), "minimax") {
		return true
	}
	return strings.HasPrefix(strings.ToLower(strings.TrimSpace(model)), "asr-1")
}

// IsMiniMaxEndpoint reports whether raw targets MiniMax's /speech_to_text endpoint.
func IsMiniMaxEndpoint(raw string) bool {
	return strings.HasSuffix(urlPathLower(raw), "/speech_to_text")
}

// IsChatCompletionsEndpoint reports whether raw targets a /chat/completions audio endpoint.
func IsChatCompletionsEndpoint(raw string) bool {
	return strings.HasSuffix(urlPathLower(raw), "/chat/completions")
}

func isChatAudioModel(model string) bool {
	m := strings.ToLower(strings.TrimSpace(model))
	// Namespaced aggregator model IDs (SiliconFlow, OpenRouter) use /audio/transcriptions.
	if m == "" || strings.Contains(m, "/") {
		return false
	}
	return (strings.HasPrefix(m, "qwen3-asr-flash") && !strings.Contains(m, "realtime")) ||
		strings.Contains(m, "qwen-audio") || strings.Contains(m, "audio-preview")
}

// Caps: an upload of at most 25 MB with a prompt, plus live Realtime
// Transcription WebSocket streaming when targeting OpenAI's own host.
func (c *Client) Caps() asr.Caps {
	return asr.Caps{File: true, Stream: c.supportsRealtime(), Prompt: true, MaxBytes: MaxBytes}
}

// Model is the model the client asks for.
func (c *Client) Model() string { return c.model }

// Transcribe uploads req's audio, in pieces under MaxBytes when it is a
// longer PCM recording. Network failures, 5xx and rate limits are
// retried once.
func (c *Client) Transcribe(ctx context.Context, req asr.FileRequest) (asr.Result, error) {
	res, err := asr.TranscribeInPieces(ctx, req, MaxBytes, c.transcribe)
	return res, asr.HideKey(err, c.key)
}

var _ asr.Diarizer = (*Client)(nil)

// Diarize transcribes one audio chunk requesting structured speaker segments
// (`response_format=diarized_json`). Callers with long recordings should chunk
// and anchor speakers across chunk boundaries (see internal/meeting.DiarizeAudio).
func (c *Client) Diarize(ctx context.Context, req asr.FileRequest) (asr.Result, error) {
	res, err := c.transcribeWithFormat(ctx, req, "diarized_json", true)
	return res, asr.HideKey(err, c.key)
}

func (c *Client) transcribe(ctx context.Context, req asr.FileRequest) (asr.Result, error) {
	return c.transcribeWithFormat(ctx, req, "json", false)
}

func (c *Client) transcribeWithFormat(ctx context.Context, req asr.FileRequest, responseFormat string, keepDiarize bool) (asr.Result, error) {
	audio, name := req.Audio, "audio.wav"
	switch req.Format {
	case "", "wav":
	case "pcm":
		audio = asr.WAV(req.Audio, req.SampleRate)
	default:
		name = "audio." + req.Format
	}
	if len(audio) > MaxBytes {
		return asr.Result{}, asr.Errorf(ID, asr.KindAudio, "the recording is %d MB, over the 25 MB limit", len(audio)>>20)
	}
	useStream := c.shouldUseHTTPStream()
	body, ctype, keyterms, err := c.buildBody(audio, name, req, responseFormat, useStream)
	if err != nil {
		return asr.Result{}, &asr.Error{Kind: asr.KindProtocol, Provider: ID, Detail: "request body", Err: err}
	}
	start := time.Now()
	var res asr.Result
	for attempt := 1; ; attempt++ {
		res, err = c.post(ctx, body, ctype, req, keyterms, keepDiarize, useStream)
		e, _ := err.(*asr.Error)
		if useStream && e != nil && isUnsupportedStreamError(e.Status, e.Code, e.Detail) {
			noHTTPStream.Store(httpStreamCacheKey(c.endpoint, c.model), true)
			useStream = false
			body, ctype, keyterms, err = c.buildBody(audio, name, req, responseFormat, false)
			if err != nil {
				return asr.Result{}, &asr.Error{Kind: asr.KindProtocol, Provider: ID, Detail: "request body", Err: err}
			}
			attempt--
			continue
		}
		if err == nil || attempt >= 2 || e == nil || !e.Retryable || ctx.Err() != nil {
			break
		}
		c.Sleep(700 * time.Millisecond)
	}
	if err != nil {
		return asr.Result{}, err
	}
	if IsMOSSDiarizeModel(c.model) && res.Text != "" {
		res.Text = stripMOSSDiarizeTags(res.Text)
	}
	res.Model, res.Latency = c.model, time.Since(start)
	return res, nil
}

func (c *Client) shouldUseHTTPStream() bool {
	if !c.ResponseStream || IsChatCompletionsEndpoint(c.endpoint) || c.Basic {
		return false
	}
	if _, rejected := noHTTPStream.Load(httpStreamCacheKey(c.endpoint, c.model)); rejected {
		return false
	}
	return true
}

func (c *Client) buildBody(audio []byte, name string, req asr.FileRequest, responseFormat string, useStream bool) ([]byte, string, bool, error) {
	if IsChatCompletionsEndpoint(c.endpoint) {
		body, ctype, err := c.chatAudioBody(audio, name, req)
		return body, ctype, false, err
	}
	return c.form(audio, name, req, responseFormat, useStream)
}

func (c *Client) chatAudioBody(audio []byte, name string, req asr.FileRequest) ([]byte, string, error) {
	dataURI := "data:" + mimeType(name) + ";base64," + base64.StdEncoding.EncodeToString(audio)
	var messages []map[string]any
	if p := Prompt(req.Prompt, req.Hints); p != "" {
		messages = append(messages, map[string]any{"role": "system", "content": p})
	}
	messages = append(messages, map[string]any{
		"role":    "user",
		"content": []map[string]any{{"type": "input_audio", "input_audio": map[string]any{"data": dataURI, "format": "wav"}}},
	})
	payload := map[string]any{"model": c.model, "messages": messages, "stream": false}
	if epLow := strings.ToLower(c.endpoint); strings.Contains(epLow, "dashscope") || strings.Contains(epLow, "aliyuncs") {
		opts := map[string]any{"enable_itn": true}
		if lang := isoLanguage(req.Lang); lang != "" {
			opts["language"] = lang
		}
		payload["asr_options"] = opts
	}
	b, err := json.Marshal(payload)
	return b, "application/json", err
}

// form builds the multipart body: file, model, response_format, then
// language and prompt when there are any. A diarizing model takes no
// prompt that would replace its instruction. MOSS takes the hints as
// keyterms (true: the body has them), or, from a server that ignores
// them, in a prompt after its instruction.
func (c *Client) form(audio []byte, name string, req asr.FileRequest, responseFormat string, useStream bool) ([]byte, string, bool, error) {
	var b bytes.Buffer
	b.Grow(len(audio) + 1024)
	w := multipart.NewWriter(&b)
	h := textproto.MIMEHeader{}
	h.Set("Content-Disposition", fmt.Sprintf(`form-data; name="file"; filename=%q`, name))
	h.Set("Content-Type", mimeType(name))
	fw, err := w.CreatePart(h)
	if err != nil {
		return nil, "", false, err
	}
	fw.Write(audio)
	fields := [][2]string{{"model", c.model}}
	miniMax := IsMiniMaxEndpoint(c.endpoint)
	if !c.Basic {
		rf := responseFormat
		if rf == "" {
			rf = "json"
		}
		fields = append(fields, [2]string{"response_format", rf})
		if useStream {
			fields = append(fields, [2]string{"stream", "true"})
		}
	}
	if lang := isoLanguage(req.Lang); lang != "" && !c.Basic && !miniMax {
		fields = append(fields, [2]string{"language", lang})
	}
	keyterms := false
	switch model := strings.ToLower(c.model); { // "OpenMOSS-Team/MOSS-Transcribe-Diarize" on a self-hosted server
	case miniMax:
	case IsMOSSHostedTarget(c.endpoint, c.model) || IsMOSSDiarizeModel(c.model):
		prompt, list := "", MOSSKeytermsJSON(req.Hints)
		if !IsMOSSHostedTarget(c.endpoint, c.model) {
			prompt = MOSSPrompt(req.Prompt)
		}
		if _, old := noKeyterms.Load(c.endpoint); old && list != "" {
			prompt = cmp.Or(prompt, mossInstruction) + " Hotwords: " + strings.Join(Keyterms(req.Hints), ", ")
		} else if list != "" {
			fields = append(fields, [2]string{"keyterms", list})
			keyterms = true
		}
		if prompt != "" {
			fields = append(fields, [2]string{"prompt", prompt})
		}
	case !strings.Contains(model, "diarize"):
		if p := Prompt(req.Prompt, req.Hints); p != "" {
			fields = append(fields, [2]string{"prompt", p})
		}
	}
	for _, f := range fields {
		if err := w.WriteField(f[0], f[1]); err != nil {
			return nil, "", false, err
		}
	}
	if err := w.Close(); err != nil {
		return nil, "", false, err
	}
	return b.Bytes(), w.FormDataContentType(), keyterms, nil
}

// post sends the request; keyterms says the body carries them.
func (c *Client) post(ctx context.Context, body []byte, ctype string, req asr.FileRequest, keyterms, keepDiarize, useStream bool) (asr.Result, error) {
	if _, ok := ctx.Deadline(); !ok {
		var cancel context.CancelFunc
		ctx, cancel = context.WithTimeout(ctx, 120*time.Second)
		defer cancel()
	}
	hr, err := http.NewRequestWithContext(ctx, http.MethodPost, c.endpoint, bytes.NewReader(body))
	if err != nil {
		return asr.Result{}, &asr.Error{Kind: asr.KindConfig, Provider: ID, Detail: "bad endpoint", Err: err}
	}
	hr.Header.Set("Content-Type", ctype)
	if useStream {
		hr.Header.Set("Accept", "text/event-stream, application/json, text/plain")
	} else {
		hr.Header.Set("Accept", "application/json, text/plain")
	}
	if c.key != "" {
		hr.Header.Set("Authorization", "Bearer "+c.key)
	}
	if IsMiniMaxEndpoint(c.endpoint) {
		if lang := isoLanguage(req.Lang); lang != "" {
			hr.Header.Set("language", lang)
		}
	}
	hr.Header.Set("User-Agent", "Voxt")
	resp, err := c.http.Do(hr)
	if err != nil {
		return asr.Result{}, asr.NetError(ctx, ID, err)
	}
	defer resp.Body.Close()
	if resp.StatusCode/100 != 2 {
		raw, err := io.ReadAll(io.LimitReader(resp.Body, 8<<20))
		if err != nil {
			return asr.Result{}, asr.NetError(ctx, ID, err)
		}
		code, msg := asr.ErrorBody(raw)
		if msg == "" {
			msg = resp.Status
		}
		if resp.StatusCode/100 == 4 && asr.NoSpeech(code, msg) {
			return asr.Result{}, nil // silence: StepFun 400 "no speech found"
		}
		return asr.Result{}, asr.HTTPError(ID, resp.StatusCode, code, msg)
	}
	respCT := strings.ToLower(resp.Header.Get("Content-Type"))
	if strings.Contains(respCT, "text/event-stream") {
		return parseSSEStream(resp.Body, keepDiarize)
	}
	raw, err := io.ReadAll(io.LimitReader(resp.Body, 8<<20))
	if err != nil {
		return asr.Result{}, asr.NetError(ctx, ID, err)
	}
	trimmed := bytes.TrimSpace(raw)
	if useStream && (bytes.HasPrefix(trimmed, []byte("data:")) || bytes.HasPrefix(trimmed, []byte("event:"))) {
		return parseSSEStream(bytes.NewReader(raw), keepDiarize)
	}
	// shortcut: this request went without hotwords; resend it with the
	// prompt if one lost request per endpoint and run turns out to matter.
	if u, err := url.Parse(c.endpoint); keyterms && !bytes.Contains(raw, []byte(`"applied_keyterms"`)) && err == nil && u.Hostname() != hostedMoss {
		noKeyterms.Store(c.endpoint, true)
	}
	if IsChatCompletionsEndpoint(c.endpoint) {
		return parseChatCompletions(raw)
	}
	return parseWithMode(raw, keepDiarize)
}

// Prompt builds the "prompt" field (prompt + comma-separated hints), capped at 800 bytes.
func Prompt(prompt string, hints []string) string {
	prompt = strings.TrimSpace(prompt)
	var terms []string
	for _, h := range hints {
		if h = strings.TrimSpace(h); h != "" {
			terms = append(terms, h)
		}
	}
	if len(terms) > 0 {
		if list := strings.Join(terms, ", "); prompt == "" {
			prompt = list
		} else {
			prompt += "\n" + list
		}
	}
	if len(prompt) > maxPrompt {
		cut := maxPrompt
		for cut > 0 && prompt[cut]&0xC0 == 0x80 {
			cut--
		}
		prompt = prompt[:cut]
	}
	return prompt
}

// ISOLanguage normalizes a BCP-47 tag to ISO-639-1 ("zh-Hans" -> "zh").
func ISOLanguage(lang string) string { return isoLanguage(lang) }

func isoLanguage(lang string) string {
	lang = strings.ToLower(strings.TrimSpace(lang))
	if i := strings.IndexAny(lang, "-_"); i > 0 {
		lang = lang[:i]
	}
	if len(lang) != 2 {
		return ""
	}
	return lang
}

func mimeType(name string) string {
	switch {
	case strings.HasSuffix(name, ".wav"):
		return "audio/wav"
	case strings.HasSuffix(name, ".m4a"):
		return "audio/mp4"
	case strings.HasSuffix(name, ".mp3"):
		return "audio/mpeg"
	default:
		return "application/octet-stream"
	}
}
