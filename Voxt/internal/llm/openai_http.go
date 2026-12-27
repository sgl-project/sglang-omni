package llm

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"io"
	"net/http"
	"slices"
	"strconv"
	"strings"
	"time"
)

// maxBody caps a non-streamed response body.
const maxBody = 32 << 20

// UserAgent is sent with every request to a remote model.
var UserAgent = "Voxt"

// send POSTs body (GETs when body is nil) and returns the response when
// the status is 2xx, else an *Error from the body. The key goes in the
// Authorization header only (x-api-key for the Messages API).
func (o *OpenAI) send(ctx context.Context, url string, body any, model string, timeout time.Duration) (*http.Response, error) {
	method, b := http.MethodGet, []byte(nil)
	if body != nil {
		var err error
		if b, err = json.Marshal(body); err != nil {
			e := newErr(CodeBadRequest, "provider", o.preset.ID, "detail", "marshal")
			e.Err = err
			return nil, e
		}
		method = http.MethodPost
	}
	stale := ""
	for attempt := 0; ; attempt++ {
		token := o.key
		var cred Credential
		if o.tokens != nil {
			var err error
			cred, err = o.tokens(ctx, stale)
			if err != nil {
				return nil, ctxErr(ctx, o.preset.ID, err, timeout)
			}
			token = cred.Token
			o.remember(token)
		}
		targetURL := url
		if base := strings.TrimRight(strings.TrimSpace(cred.BaseURL), "/"); base != "" && o.preset.BaseURL != "" && strings.HasPrefix(targetURL, o.preset.BaseURL) && !strings.Contains(o.preset.BaseURL, "127.0.0.1") && !strings.Contains(o.preset.BaseURL, "localhost") {
			targetURL = base + strings.TrimPrefix(targetURL, o.preset.BaseURL)
		}
		req, err := http.NewRequestWithContext(ctx, method, targetURL, bytes.NewReader(b))
		if err != nil {
			e := newErr(CodeConfig, "provider", o.preset.ID, "field", "baseURL")
			e.Err = err
			return nil, e
		}
		req.Header.Set("User-Agent", UserAgent)
		for k, v := range o.preset.Headers {
			req.Header.Set(k, v)
		}
		if body != nil {
			req.Header.Set("Content-Type", "application/json")
		}
		switch {
		case o.messagesAPI():
			req.Header.Set("anthropic-version", anthropicVersion)
			if token != "" {
				req.Header.Set("x-api-key", token)
			}
		case token != "":
			req.Header.Set("Authorization", "Bearer "+token)
		}
		resp, err := o.client.Do(req)
		if err != nil {
			return nil, ctxErr(ctx, o.preset.ID, err, timeout)
		}
		if resp.StatusCode/100 == 2 {
			return resp, nil
		}
		// A signed-in token the server refuses may just be stale: one fresh
		// one, one more try.
		if resp.StatusCode == http.StatusUnauthorized && o.tokens != nil && attempt == 0 {
			resp.Body.Close()
			stale = token
			continue
		}
		return nil, o.failed(resp, model)
	}
}

// Connect opens a connection to the server, which the client keeps for
// the next chat: a HEAD request for the root, without the key. Whatever
// the server answers, the connection is open. Nothing is sent to a service
// one signs in to, whose API is not a public one.
func (o *OpenAI) Connect(ctx context.Context) error {
	if o.preset.SignIn {
		return nil
	}
	ctx, cancel := context.WithTimeout(ctx, ProbeTimeout)
	defer cancel()
	req, err := http.NewRequestWithContext(ctx, http.MethodHead, o.preset.BaseURL, nil)
	if err != nil {
		e := newErr(CodeConfig, "provider", o.preset.ID, "field", "baseURL")
		e.Err = err
		return e
	}
	req.Header.Set("User-Agent", UserAgent)
	client := *o.client // the same connections
	client.CheckRedirect = func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse }
	resp, err := client.Do(req)
	if err != nil {
		return o.scrub(ctxErr(ctx, o.preset.ID, err, ProbeTimeout))
	}
	return resp.Body.Close()
}

// Models lists the IDs of the models the server has (GET {root}/models,
// which Ollama, LM Studio and oMLX answer as OpenAI does). A server on
// this Mac answers with what is installed, kept in its order. A service
// with a key answers with everything it sells, so only the models that
// chat stay, the newest first.
func (o *OpenAI) Models(ctx context.Context) ([]string, error) {
	ctx, cancel := context.WithTimeout(ctx, ProbeTimeout)
	defer cancel()
	resp, err := o.send(ctx, o.preset.BaseURL+"/models", nil, "", ProbeTimeout)
	if err != nil {
		return nil, o.scrub(ctxErr(ctx, o.preset.ID, err, ProbeTimeout))
	}
	defer resp.Body.Close()
	var list struct {
		Data []listedModel `json:"data"`
	}
	if err := json.NewDecoder(io.LimitReader(resp.Body, maxBody)).Decode(&list); err != nil {
		e := newErr(CodeInvalidJSON, "provider", o.preset.ID)
		e.Err = err
		return nil, e
	}
	if !o.preset.KeyOptional {
		list.Data = slices.DeleteFunc(list.Data, func(m listedModel) bool { return !chatModel(m.ID) })
		slices.SortStableFunc(list.Data, func(a, b listedModel) int { return b.made().Compare(a.made()) })
	}
	var ids []string
	for _, m := range list.Data {
		if m.ID != "" && !slices.Contains(ids, m.ID) {
			ids = append(ids, m.ID)
		}
	}
	return ids, nil
}

// listedModel is one entry of GET /models. OpenAI dates a model with
// created (Unix seconds), Anthropic with created_at (RFC 3339); others
// send neither, or another type, which must not fail the list.
type listedModel struct {
	ID        string          `json:"id"`
	Created   json.RawMessage `json:"created"`
	CreatedAt json.RawMessage `json:"created_at"`
}

// made is when the model came out; zero when the entry does not say.
func (m listedModel) made() time.Time {
	var secs float64
	if json.Unmarshal(m.Created, &secs) == nil && secs > 0 {
		return time.Unix(int64(secs), 0)
	}
	var at time.Time
	_ = json.Unmarshal(m.CreatedAt, &at)
	return at
}

// notChat marks, in a model ID, a model that does not answer chat
// requests: embeddings, speech, pictures, video, moderation, the old
// completion models.
var notChat = []string{
	"embed", "tts", "whisper", "transcribe", "audio", "realtime", "dall-e", "image", "sora", "veo", "video",
	"moderation", "guard", "rerank", "babbage", "davinci", "turbo-instruct",
}

// chatModel reports whether a listed model ID is one to offer for chat.
func chatModel(id string) bool {
	id = strings.ToLower(id)
	return !slices.ContainsFunc(notChat, func(mark string) bool { return strings.Contains(id, mark) })
}

// failed is the error of a response that is not 2xx.
func (o *OpenAI) failed(resp *http.Response, model string) error {
	defer resp.Body.Close()
	raw, _ := io.ReadAll(io.LimitReader(resp.Body, 64*1024))
	detail := errorDetail(o.hide(raw))
	if o.needsResponses(resp.StatusCode, detail) {
		e := newErr(CodeResponsesOnly, "provider", o.preset.ID, "model", model)
		e.Status = resp.StatusCode
		return e
	}
	if o.preset.SignIn {
		if e := planError(o.preset.ID, resp.StatusCode, detail); e != nil {
			e.Status, e.RetryAfter = resp.StatusCode, parseRetryAfter(resp.Header)
			return e
		}
	}
	// A 404 whose words do not mention a model is a path the server does
	// not serve (Ollama's "404 page not found"): the address is wrong, not
	// the model (#3950). A signed-in service's address is fixed.
	if resp.StatusCode == http.StatusNotFound && !o.preset.SignIn && !strings.Contains(strings.ToLower(detail), "model") {
		e := newErr(CodeAddress, "provider", o.preset.ID, "status", "404", "detail", clip(detail, 300))
		e.Status = resp.StatusCode
		return e
	}
	return HTTPError(o.preset.ID, model, resp.StatusCode, detail, parseRetryAfter(resp.Header))
}

// hide blanks the key out of a server's words before they are clipped
// into an error's detail: once clipped, a key's first half no longer
// matches the key that scrub looks for.
func (o *OpenAI) hide(raw []byte) []byte {
	for _, secret := range o.secrets() {
		raw = bytes.ReplaceAll(raw, []byte(secret), []byte("[key]"))
	}
	return raw
}

// secrets are the key and the tokens used so far, for blanking out of
// what a server said. Very short ones would blank out ordinary words.
func (o *OpenAI) secrets() []string {
	o.mu.Lock()
	defer o.mu.Unlock()
	out := o.seen[:len(o.seen):len(o.seen)]
	if len(o.key) >= 4 {
		out = append(out, o.key)
	}
	return out
}

func (o *OpenAI) remember(token string) {
	if len(token) < 4 {
		return
	}
	o.mu.Lock()
	defer o.mu.Unlock()
	if !slices.Contains(o.seen, token) {
		o.seen = append(o.seen, token)
	}
}

type chatError struct {
	Message string `json:"message"`
	Type    string `json:"type"`
	Code    any    `json:"code"` // string, number or null
}

// Only known identifiers and HTTP error codes may reach logs from an answer.
func (e chatError) status() (int, string) {
	code, _ := e.Code.(string)
	if n, ok := e.Code.(float64); ok {
		code = strconv.FormatFloat(n, 'f', -1, 64)
	}
	for _, name := range []string{code, e.Type} {
		switch name {
		case "insufficient_quota", "rate_limit_exceeded", "rate_limit_error":
			return 429, name
		case "invalid_api_key", "authentication_error", "account_deactivated":
			return 401, name
		case "invalid_request_error", "context_length_exceeded", "model_not_found":
			return 400, name
		case "server_error", "api_error":
			return 500, name
		}
	}
	if n, err := strconv.Atoi(code); err == nil && n >= 400 && n < 600 && (e.Type != "" || e.Message != "") {
		return n, strconv.Itoa(n)
	}
	return 0, ""
}

func (o *OpenAI) chatFailure(r oaResponse) *Error {
	var e chatError
	if json.Unmarshal(r.Error, &e) == nil {
		if status, reason := e.status(); status != 0 {
			return HTTPError(o.preset.ID, r.Model, status, reason, 0).with("reason", reason)
		}
	}
	return HTTPError(o.preset.ID, r.Model, 500, string(o.hide(r.Error)), 0)
}

// errorDetail pulls the message out of the usual error bodies:
// {"error":{"message":…,"code":…}}, {"error":"…"}, {"message":…}, {"detail":…}.
func errorDetail(raw []byte) string {
	var v struct {
		Error   json.RawMessage `json:"error"`
		Message string          `json:"message"`
		Detail  any             `json:"detail"`
	}
	if json.Unmarshal(raw, &v) != nil {
		return strings.TrimSpace(string(raw))
	}
	if len(v.Error) > 0 {
		var s string
		if json.Unmarshal(v.Error, &s) == nil {
			return s
		}
		var o chatError
		if json.Unmarshal(v.Error, &o) == nil {
			parts := []string{}
			for _, p := range []any{o.Type, o.Code, o.Message} {
				if s, ok := p.(string); ok && s != "" {
					parts = append(parts, s)
				}
			}
			if len(parts) > 0 {
				return strings.Join(parts, ": ")
			}
		}
	}
	if v.Message != "" {
		return v.Message
	}
	if v.Detail != nil {
		b, _ := json.Marshal(v.Detail)
		return string(b)
	}
	return strings.TrimSpace(string(raw))
}

// parseRetryAfter reads Retry-After (seconds or HTTP date) and the
// OpenAI-style retry-after-ms.
func parseRetryAfter(h http.Header) time.Duration {
	if ms := h.Get("retry-after-ms"); ms != "" {
		if f, err := strconv.ParseFloat(ms, 64); err == nil && f > 0 {
			return time.Duration(f * float64(time.Millisecond))
		}
	}
	v := h.Get("Retry-After")
	if v == "" {
		return 0
	}
	if f, err := strconv.ParseFloat(v, 64); err == nil && f > 0 {
		return time.Duration(f * float64(time.Second))
	}
	if t, err := http.ParseTime(v); err == nil {
		if d := time.Until(t); d > 0 {
			return d
		}
	}
	return 0
}

// withJSONInstruction returns msgs with an instruction to answer in JSON
// (and the schema, when withSchema) appended to the system message (one
// is added when there is none), for servers without a native JSON mode.
func withJSONInstruction(msgs []Message, s *Schema, withSchema bool) []Message {
	var b strings.Builder
	b.WriteString("\n\nReply with a single JSON value only: no prose, no Markdown fences.")
	if withSchema && s != nil {
		js, _ := json.Marshal(s)
		b.WriteString(" It must match this JSON Schema:\n")
		b.Write(js)
	}
	instr := b.String()
	out := make([]Message, 0, len(msgs)+1)
	added := false
	for _, m := range msgs {
		if m.Role == System && !added {
			m.Content += instr
			added = true
		}
		out = append(out, m)
	}
	if !added {
		out = append([]Message{{Role: System, Content: strings.TrimSpace(instr)}}, out...)
	}
	return out
}

func normFinish(r string) string {
	switch r {
	case "stop", "end_turn", "stop_sequence", "eos":
		return FinishStop
	case "length", "max_tokens":
		return FinishLength
	case "content_filter", "refusal", "safety":
		return FinishFilter
	case "":
		return ""
	}
	return FinishOther
}

// readSSE calls fn with the data of every Server-Sent Event in r until
// EOF, an error, or fn returning false. Lines are capped at 4 MiB.
func readSSE(r io.Reader, fn func(data string) bool) error {
	sc := bufio.NewScanner(r)
	sc.Buffer(make([]byte, 64*1024), 4<<20)
	var data strings.Builder
	hasData := false
	flush := func() bool {
		if !hasData {
			return true
		}
		ok := fn(data.String())
		hasData = false
		data.Reset()
		return ok
	}
	for sc.Scan() {
		line := sc.Text()
		if line == "" {
			if !flush() {
				return nil
			}
			continue
		}
		field, value, _ := strings.Cut(line, ":")
		if field != "data" {
			continue // comments (keep-alives such as ": OPENROUTER PROCESSING"), event names, ids
		}
		if hasData {
			data.WriteByte('\n')
		}
		data.WriteString(strings.TrimPrefix(value, " "))
		hasData = true
	}
	if err := sc.Err(); err != nil {
		return err
	}
	flush()
	return nil
}
