// Package openai is the OpenAI-compatible file transcriber: one
// multipart upload to …/audio/transcriptions after the recording stops.
// OpenAI itself, and the services that speak its API (StepFun, Zhipu's
// GLM-ASR) with their endpoint and model. The ASR prompt goes in the
// "prompt" field, with the dictionary's terms folded into it.
package openai

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"io"
	"mime/multipart"
	"net/http"
	"net/textproto"
	"net/url"
	"regexp"
	"strconv"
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
	Basic            bool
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

// IsMOSSDiarizeModel reports whether model emits inline MOSS speaker/timestamp tags.
func IsMOSSDiarizeModel(model string) bool {
	m := strings.ToLower(strings.TrimSpace(model))
	return strings.Contains(m, "moss") && strings.Contains(m, "diarize")
}

// IsMOSSHostedTarget reports whether endpoint/model targets MOSI.AI's hosted MOSS ASR API
// (`api.mosi.cn` or hosted `moss-transcribe-diarize-pro`/`flash` model IDs), which uses
// `keyterms` (JSON array, max 20 items) instead of OpenAI's `prompt` field.
func IsMOSSHostedTarget(endpoint, model string) bool {
	if u, err := url.Parse(endpoint); err == nil {
		host := strings.ToLower(u.Hostname())
		if host == "api.mosi.cn" || strings.HasSuffix(host, ".mosi.cn") {
			return true
		}
	}
	m := strings.ToLower(strings.TrimSpace(model))
	if strings.Contains(m, "/") {
		return false
	}
	return strings.HasPrefix(m, "moss-transcribe-diarize-pro") ||
		strings.HasPrefix(m, "moss-transcribe-diarize-flash") ||
		m == "moss-transcribe-diarize"
}

const (
	mossMaxKeyterms       = 20
	mossMaxKeytermLen     = 30
	selfHostedMaxKeyterms = 200
)

// KeytermsJSON formats dictionary hints into a bounded JSON array string
// (deduplicated in input priority order). maxItems <= 0 means unbounded;
// maxRunes <= 0 skips per-term rune truncation. Returns "" when empty.
func KeytermsJSON(hints []string, maxItems, maxRunes int) string {
	if len(hints) == 0 {
		return ""
	}
	capHint := len(hints)
	if maxItems > 0 && capHint > maxItems {
		capHint = maxItems
	}
	seen := make(map[string]struct{}, capHint)
	terms := make([]string, 0, capHint)
	for _, raw := range hints {
		t := strings.TrimSpace(raw)
		if t == "" {
			continue
		}
		if maxRunes > 0 {
			runes := []rune(t)
			if len(runes) > maxRunes {
				t = strings.TrimSpace(string(runes[:maxRunes]))
				if t == "" {
					continue
				}
			}
		}
		if _, dup := seen[t]; dup {
			continue
		}
		seen[t] = struct{}{}
		terms = append(terms, t)
		if maxItems > 0 && len(terms) >= maxItems {
			break
		}
	}
	if len(terms) == 0 {
		return ""
	}
	b, err := json.Marshal(terms)
	if err != nil {
		return ""
	}
	return string(b)
}

// MOSSKeytermsJSON formats dictionary hints into hosted MOSS's bounded JSON
// array string (at most 20 unique non-empty terms, each <= 30 runes).
func MOSSKeytermsJSON(hints []string) string {
	return KeytermsJSON(hints, mossMaxKeyterms, mossMaxKeytermLen)
}

// SelfHostedKeytermsJSON formats dictionary hints for self-hosted sglang-omni
// servers (at most 200 unique non-empty terms).
func SelfHostedKeytermsJSON(hints []string) string {
	return KeytermsJSON(hints, selfHostedMaxKeyterms, 0)
}

// MOSSInlineTagPattern matches inline MOSS speaker/timestamp tags such as
// [S01], [0.11], [12,34], [0.00-1.20], and leading orphan tags like 0.00] or S01].
const MOSSInlineTagPattern = `(?:\[\s*(?:S\d+|\d+(?:[.,]\d+)?(?:\s*-\s*\d+(?:[.,]\d+)?)?)\s*\]|(?:^|\s)(?:S\d+|\d+(?:[.,]\d+)?)\])`

var mossInlineTagRE = regexp.MustCompile(MOSSInlineTagPattern)
var mossLeadingOrphanRE = regexp.MustCompile(`^(?:\s*(?:S\d+|\d+(?:[.,]\d+)?)\])+`)

func isASCIIWord(b byte) bool {
	return (b >= 'a' && b <= 'z') || (b >= 'A' && b <= 'Z') || (b >= '0' && b <= '9')
}

var mossWhitespaceRE = regexp.MustCompile(`\s+`)

func stripMOSSDiarizeTags(text string) string {
	s := mossLeadingOrphanRE.ReplaceAllString(text, "")
	locs := mossInlineTagRE.FindAllStringIndex(s, -1)
	if len(locs) == 0 {
		return strings.TrimSpace(mossWhitespaceRE.ReplaceAllString(s, " "))
	}
	var out strings.Builder
	out.Grow(len(s))
	prev := 0
	for _, loc := range locs {
		out.WriteString(s[prev:loc[0]])
		// Insert a space only when joining two ASCII word characters so CJK
		// text never picks up stray spaces across stripped timestamps/speakers.
		if out.Len() > 0 && loc[1] < len(s) {
			left := out.String()[out.Len()-1]
			right := s[loc[1]]
			if isASCIIWord(left) && isASCIIWord(right) {
				out.WriteByte(' ')
			}
		}
		prev = loc[1]
	}
	out.WriteString(s[prev:])
	return strings.TrimSpace(mossWhitespaceRE.ReplaceAllString(out.String(), " "))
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
	body, ctype, err := c.buildBodyWithFormat(audio, name, req, responseFormat)
	if err != nil {
		return asr.Result{}, &asr.Error{Kind: asr.KindProtocol, Provider: ID, Detail: "request body", Err: err}
	}
	start := time.Now()
	var res asr.Result
	for attempt := 1; ; attempt++ {
		res, err = c.postWithMode(ctx, body, ctype, req, keepDiarize)
		e, _ := err.(*asr.Error)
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

func (c *Client) buildBody(audio []byte, name string, req asr.FileRequest) ([]byte, string, error) {
	return c.buildBodyWithFormat(audio, name, req, "json")
}

func (c *Client) buildBodyWithFormat(audio []byte, name string, req asr.FileRequest, responseFormat string) ([]byte, string, error) {
	if IsChatCompletionsEndpoint(c.endpoint) {
		return c.chatAudioBody(audio, name, req)
	}
	return c.formWithFormat(audio, name, req, responseFormat)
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
// language and prompt when there are any.
func (c *Client) form(audio []byte, name string, req asr.FileRequest) ([]byte, string, error) {
	return c.formWithFormat(audio, name, req, "json")
}

func (c *Client) formWithFormat(audio []byte, name string, req asr.FileRequest, responseFormat string) ([]byte, string, error) {
	var b bytes.Buffer
	b.Grow(len(audio) + 1024)
	w := multipart.NewWriter(&b)
	h := textproto.MIMEHeader{}
	h.Set("Content-Disposition", fmt.Sprintf(`form-data; name="file"; filename=%q`, name))
	h.Set("Content-Type", mimeType(name))
	fw, err := w.CreatePart(h)
	if err != nil {
		return nil, "", err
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
	}
	if lang := isoLanguage(req.Lang); lang != "" && !c.Basic && !miniMax {
		fields = append(fields, [2]string{"language", lang})
	}
	lowerModel := strings.ToLower(c.model)
	mossHosted := IsMOSSHostedTarget(c.endpoint, c.model)
	mossSelfHosted := !mossHosted && IsMOSSDiarizeModel(c.model)
	skipPrompt := miniMax || mossHosted || (strings.Contains(lowerModel, "gpt-4o") && strings.Contains(lowerModel, "diarize"))
	if mossHosted {
		if kt := MOSSKeytermsJSON(req.Hints); kt != "" {
			fields = append(fields, [2]string{"keyterms", kt})
		}
	} else if mossSelfHosted {
		// Self-hosted sglang-omni MTD: pass structured keyterms (up to 200) and
		// never overwrite `prompt` with bare dictionary hints.
		if kt := SelfHostedKeytermsJSON(req.Hints); kt != "" {
			fields = append(fields, [2]string{"keyterms", kt})
		}
		if p := strings.TrimSpace(req.Prompt); p != "" {
			fields = append(fields, [2]string{"prompt", p})
		}
	} else if p := Prompt(req.Prompt, req.Hints); p != "" && !skipPrompt {
		fields = append(fields, [2]string{"prompt", p})
	}
	for _, f := range fields {
		if err := w.WriteField(f[0], f[1]); err != nil {
			return nil, "", err
		}
	}
	if err := w.Close(); err != nil {
		return nil, "", err
	}
	return b.Bytes(), w.FormDataContentType(), nil
}

func (c *Client) post(ctx context.Context, body []byte, ctype string, req asr.FileRequest) (asr.Result, error) {
	return c.postWithMode(ctx, body, ctype, req, false)
}

func (c *Client) postWithMode(ctx context.Context, body []byte, ctype string, req asr.FileRequest, keepDiarize bool) (asr.Result, error) {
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
	hr.Header.Set("Accept", "application/json, text/plain")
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
	raw, err := io.ReadAll(io.LimitReader(resp.Body, 8<<20))
	if err != nil {
		return asr.Result{}, asr.NetError(ctx, ID, err)
	}
	if resp.StatusCode/100 != 2 {
		code, msg := asr.ErrorBody(raw)
		if msg == "" {
			msg = resp.Status
		}
		if resp.StatusCode/100 == 4 && asr.NoSpeech(code, msg) {
			return asr.Result{}, nil // silence: StepFun 400 "no speech found"
		}
		return asr.Result{}, asr.HTTPError(ID, resp.StatusCode, code, msg)
	}
	if IsChatCompletionsEndpoint(c.endpoint) {
		return parseChatCompletions(raw)
	}
	return parseWithMode(raw, keepDiarize)
}

func parseChatCompletions(raw []byte) (asr.Result, error) {
	var v struct {
		Choices []struct {
			Message struct {
				Content json.RawMessage `json:"content"`
			} `json:"message"`
		} `json:"choices"`
		Error json.RawMessage `json:"error"`
	}
	if err := json.Unmarshal(raw, &v); err != nil || len(v.Choices) == 0 && (len(v.Error) == 0 || string(v.Error) == "null") {
		return parse(raw)
	}
	if len(v.Error) > 0 && string(v.Error) != "null" {
		code, msg := asr.ErrorBody(raw)
		return asr.Result{}, asr.HTTPError(ID, http.StatusOK, code, msg)
	}
	content := v.Choices[0].Message.Content
	var text string
	if json.Unmarshal(content, &text) == nil {
		return asr.Result{Text: strings.TrimSpace(text)}, nil
	}
	var parts []struct {
		Text string `json:"text"`
	}
	if json.Unmarshal(content, &parts) == nil {
		var b strings.Builder
		for _, p := range parts {
			b.WriteString(p.Text)
		}
		return asr.Result{Text: strings.TrimSpace(b.String())}, nil
	}
	return asr.Result{}, nil
}

// parse reads {"text": …} (with "language" and "duration" in the
// verbose format), or a plain text answer.
func parse(raw []byte) (asr.Result, error) {
	return parseWithMode(raw, false)
}

func parseWithMode(raw []byte, keepDiarize bool) (asr.Result, error) {
	s := strings.TrimSpace(string(raw))
	if !strings.HasPrefix(s, "{") {
		res := asr.Result{Text: s}
		if keepDiarize {
			res.Segments = parseInlineMOSSSegments(s)
		}
		return res, nil
	}
	var v struct {
		Text     *string `json:"text"`
		Language string  `json:"language"`
		Duration float64 `json:"duration"`
		Segments []struct {
			Start   float64 `json:"start"`
			End     float64 `json:"end"`
			Speaker string  `json:"speaker"`
			Text    string  `json:"text"`
		} `json:"segments"`
		Error json.RawMessage `json:"error"`
	}
	if err := json.Unmarshal(raw, &v); err != nil {
		return asr.Result{}, &asr.Error{Kind: asr.KindProtocol, Provider: ID, Detail: asr.Clip(s, 200), Err: err}
	}
	if len(v.Error) > 0 && string(v.Error) != "null" {
		code, msg := asr.ErrorBody(raw)
		return asr.Result{}, asr.HTTPError(ID, 500, code, msg)
	}
	var text string
	switch {
	case v.Text != nil && (strings.TrimSpace(*v.Text) != "" || len(v.Segments) == 0):
		text = *v.Text
	case len(v.Segments) > 0:
		parts := make([]string, 0, len(v.Segments))
		for _, sg := range v.Segments {
			parts = append(parts, strings.TrimSpace(sg.Text))
		}
		text = strings.Join(parts, " ")
	default:
		return asr.Result{}, &asr.Error{Kind: asr.KindProtocol, Provider: ID, Detail: "the answer has no text: " + asr.Clip(s, 200)}
	}
	var segs []asr.SpeakerSegment
	if keepDiarize {
		if len(v.Segments) > 0 {
			segs = make([]asr.SpeakerSegment, 0, len(v.Segments))
			for _, sg := range v.Segments {
				cleanText := strings.TrimSpace(stripMOSSDiarizeTags(sg.Text))
				if cleanText == "" {
					continue
				}
				startDur := time.Duration(max(sg.Start, 0) * float64(time.Second))
				endDur := time.Duration(max(sg.End, sg.Start) * float64(time.Second))
				segs = append(segs, asr.SpeakerSegment{
					Start:   startDur,
					End:     endDur,
					Speaker: strings.TrimSpace(sg.Speaker),
					Text:    cleanText,
				})
			}
		} else if parsed := parseInlineMOSSSegments(text); len(parsed) > 0 {
			segs = parsed
		}
	}
	return asr.Result{
		Text:     strings.TrimSpace(text),
		Lang:     v.Language,
		Duration: time.Duration(v.Duration * float64(time.Second)),
		Segments: segs,
	}, nil
}

// parseInlineMOSSSegments parses MOSS inline transcript tags such as
// `[0.12][S01] Hello [3.45][3.60][S02] World [5.00]` as a fallback when a
// server returns plain tagged text instead of structured `segments`.
func parseInlineMOSSSegments(raw string) []asr.SpeakerSegment {
	if !strings.Contains(raw, "[S") && !strings.Contains(raw, "[s") {
		return nil
	}
	var out []asr.SpeakerSegment
	cur := asr.SpeakerSegment{}
	var buf strings.Builder
	flush := func(endSec float64) {
		txt := strings.TrimSpace(buf.String())
		buf.Reset()
		if txt == "" || cur.Speaker == "" {
			return
		}
		if endSec > 0 {
			cur.End = time.Duration(endSec * float64(time.Second))
		}
		if cur.End < cur.Start {
			cur.End = cur.Start
		}
		cur.Text = txt
		out = append(out, cur)
	}
	i := 0
	for i < len(raw) {
		if raw[i] == '[' {
			if closeIdx := strings.IndexByte(raw[i+1:], ']'); closeIdx >= 0 {
				tag := strings.TrimSpace(raw[i+1 : i+1+closeIdx])
				if sec, ok := parseBracketSeconds(tag); ok {
					if buf.Len() > 0 && cur.Speaker != "" {
						flush(sec)
						cur = asr.SpeakerSegment{}
					} else {
						cur.Start = time.Duration(sec * float64(time.Second))
					}
					i += closeIdx + 2
					continue
				}
				if len(tag) >= 2 && (tag[0] == 'S' || tag[0] == 's') && isDigits(tag[1:]) {
					if buf.Len() > 0 && cur.Speaker != "" {
						flush(0)
						cur = asr.SpeakerSegment{Start: cur.End}
					}
					cur.Speaker = tag
					i += closeIdx + 2
					continue
				}
			}
		}
		buf.WriteByte(raw[i])
		i++
	}
	if buf.Len() > 0 && cur.Speaker != "" {
		flush(0)
	}
	return out
}

func parseBracketSeconds(s string) (float64, bool) {
	if s == "" {
		return 0, false
	}
	// Accept "12.34" or "00:12.34"
	if strings.Contains(s, ":") {
		parts := strings.Split(s, ":")
		if len(parts) == 2 {
			m, err1 := strconv.ParseFloat(parts[0], 64)
			sec, err2 := strconv.ParseFloat(parts[1], 64)
			if err1 == nil && err2 == nil && m >= 0 && sec >= 0 {
				return m*60 + sec, true
			}
		}
		return 0, false
	}
	v, err := strconv.ParseFloat(s, 64)
	if err != nil || v < 0 {
		return 0, false
	}
	return v, true
}

func isDigits(s string) bool {
	if s == "" {
		return false
	}
	for i := 0; i < len(s); i++ {
		if s[i] < '0' || s[i] > '9' {
			return false
		}
	}
	return true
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
