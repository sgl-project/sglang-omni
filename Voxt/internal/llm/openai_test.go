package llm

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
)

// fakeServer is a scripted OpenAI-compatible server: each request gets
// the next handler (the last one repeats). It records the requests.
type fakeServer struct {
	srv   *httptest.Server
	mu    sync.Mutex
	steps []http.HandlerFunc
	reqs  []recorded
}

type recorded struct {
	Path   string
	Header http.Header
	Body   map[string]any
}

func newFakeServer(t *testing.T, steps ...http.HandlerFunc) *fakeServer {
	f := &fakeServer{steps: steps}
	f.srv = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		raw, _ := io.ReadAll(r.Body)
		var body map[string]any
		_ = json.Unmarshal(raw, &body)
		f.mu.Lock()
		h := f.steps[min(len(f.reqs), len(f.steps)-1)]
		f.reqs = append(f.reqs, recorded{r.URL.Path, r.Header.Clone(), body})
		f.mu.Unlock()
		h(w, r)
	}))
	t.Cleanup(f.srv.Close)
	return f
}

func (f *fakeServer) requests() []recorded {
	f.mu.Lock()
	defer f.mu.Unlock()
	return append([]recorded(nil), f.reqs...)
}

func jsonReply(status int, v any) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(status)
		_ = json.NewEncoder(w).Encode(v)
	}
}

func oaText(text string) map[string]any {
	return map[string]any{
		"model":   "m-reported",
		"choices": []any{map[string]any{"message": map[string]any{"role": "assistant", "content": text}, "finish_reason": "stop"}},
		"usage": map[string]any{"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18,
			"prompt_tokens_details": map[string]any{"cached_tokens": 5}},
	}
}

func sse(events ...string) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		for _, e := range events {
			fmt.Fprint(w, e)
			w.(http.Flusher).Flush()
		}
	}
}

// presetAt is preset id served by base (a loopback test server).
func presetAt(t *testing.T, id, base string) Preset {
	t.Helper()
	p, err := ProviderConfig{ID: id, BaseURL: base + "/v1"}.Resolve()
	if err != nil {
		t.Fatal(err)
	}
	return p
}

func TestOpenAIChat(t *testing.T) {
	f := newFakeServer(t, jsonReply(200, oaText("hola")))
	c := &Client{Backend: NewOpenAI(presetAt(t, "openai", f.srv.URL), "sk-test", f.srv.Client())}
	resp, err := c.Chat(context.Background(), Request{
		Model:       "gpt-x",
		Messages:    []Message{{Role: System, Content: "sys"}, {Role: User, Content: "hello"}},
		Temperature: ptr(0.2), MaxTokens: 50, Stop: []string{"\n\n"},
	})
	if err != nil {
		t.Fatal(err)
	}
	if resp.Text != "hola" || resp.Model != "m-reported" || resp.Provider != "openai" || resp.FinishReason != FinishStop || resp.Usage.TotalTokens != 18 || resp.Usage.CachedTokens != 5 {
		t.Fatalf("resp %+v", resp)
	}
	r := f.requests()[0]
	if r.Path != "/v1/chat/completions" || r.Header.Get("Authorization") != "Bearer sk-test" || r.Header.Get("User-Agent") != UserAgent {
		t.Fatalf("req %+v", r)
	}
	if r.Body["model"] != "gpt-x" || r.Body["temperature"] != 0.2 || r.Body["max_completion_tokens"] != 50.0 || r.Body["stream"] != nil {
		t.Fatalf("body %v", r.Body)
	}
	if msgs := r.Body["messages"].([]any); len(msgs) != 2 || msgs[0].(map[string]any)["role"] != "system" {
		t.Fatalf("messages %v", msgs)
	}
}

func TestOpenAIErrorWithOKStatus(t *testing.T) {
	const quota = `{"error":{"type":"insufficient_quota","code":"429"}}`
	for _, tc := range []struct {
		name   string
		reply  http.HandlerFunc
		stream bool
	}{
		{"body", jsonReply(200, json.RawMessage(quota)), false},
		{"event", sse("data: " + quota + "\n\n"), true},
		{"body instead of events", jsonReply(200, json.RawMessage(quota)), true},
		{"answer", jsonReply(200, oaText(quota)), false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			f := newFakeServer(t, tc.reply)
			c := &Client{Backend: NewOpenAI(presetAt(t, "openai", f.srv.URL), "sk-test", f.srv.Client()), Sleep: noSleep, Meter: &Meter{}}
			req := Request{Skill: SkillTranscribeEnhance, Messages: msgs("spoken")}
			if tc.stream {
				req.OnDelta = func(string) {}
			}
			resp, err := c.Chat(t.Context(), req)
			if Code(err) != CodeRateLimited || resp.Text != "" || len(f.requests()) != 1 {
				t.Fatalf("response %+v, error %v, requests %d", resp, err, len(f.requests()))
			}
			if records := c.Meter.Snapshot(); len(records) != 1 || records[0].Failures != 1 {
				t.Fatalf("usage %+v", records)
			}
		})
	}
}

func TestCleanupJSON(t *testing.T) {
	const quota = `{"error":{"type":"insufficient_quota","code":429}}`
	for _, tc := range []struct {
		name, input, answer string
		skill               Skill
		wantCode            string
	}{
		{"tagged error", "spoken", "<output>" + quota + "</output>", SkillTranscribeEnhance, CodeRateLimited},
		{"server error", "spoken", `{"error":{"message":"busy","type":"server_error","code":null}}`, SkillTranscribeEnhance, CodeServer},
		{"account", "spoken", `{"error":{"type":"invalid_request_error","code":"account_deactivated"}}`, SkillTranscribeEnhance, CodeAuth},
		{"numeric status", "spoken", `{"error":{"message":"invalid request","code":400}}`, SkillTranscribeEnhance, CodeBadRequest},
		{"previous block", "<before>" + quota + "</before>\n<input>spoken</input>", quota, SkillTranscribeEnhance, CodeRateLimited},
		{"dictated envelope", "<input>\n" + quota + "\n</input>", `{ "error": {"code": 429, "type": "insufficient_quota"} }`, SkillTranscribeEnhance, ""},
		{"ordinary JSON", "error message try again", `{"error":{"message":"try again"}}`, SkillTranscribeEnhance, ""},
		{"other fields", "spoken", `{"error":{"type":"server_error"},"retries":2}`, SkillTranscribeEnhance, ""},
		{"quoted in prose", "spoken", "Example: " + quota, SkillTranscribeEnhance, ""},
		{"rewrite", "write an example", quota, SkillRewrite, ""},
	} {
		t.Run(tc.name, func(t *testing.T) {
			c := &Client{Backend: &fakeBackend{steps: []step{text(tc.answer)}}}
			resp, err := c.Chat(t.Context(), Request{Skill: tc.skill, Messages: msgs(tc.input)})
			wantText := tc.answer
			if tc.wantCode != "" {
				wantText = ""
			}
			if Code(err) != tc.wantCode || resp.Text != wantText {
				t.Fatalf("text %q, error %v", resp.Text, err)
			}
		})
	}
}

// TestOpenAIRelaxesGeneration: a rejected temperature or top_p that came
// from the setup's settings (or its Extra Body) is dropped too; a rejection
// naming something the body does not carry is not retried.
func TestOpenAIRelaxesGeneration(t *testing.T) {
	reject := jsonReply(400, map[string]any{"error": map[string]any{"message": "Unsupported value: 'temperature' does not support 0.2"}})
	for name, g := range map[string]Generation{
		"temperature": {Temperature: ptr(0.2)},
		"top_p":       {TopP: ptr(0.9)},
		"extra body":  {ExtraBody: map[string]any{"temperature": 0.2}},
	} {
		f := newFakeServer(t, reject, jsonReply(200, oaText("ok")))
		p := presetAt(t, "openai", f.srv.URL)
		p.Generation = g
		c := NewOpenAI(p, "k", f.srv.Client())
		if _, err := c.Chat(context.Background(), Request{Messages: msgs("hi")}); err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		rs := f.requests()
		if len(rs) != 2 || rs[1].Body["temperature"] != nil || rs[1].Body["top_p"] != nil {
			t.Fatalf("%s: requests %+v", name, rs)
		}
	}
	// Nothing to drop: not resent.
	f := newFakeServer(t, reject)
	c := NewOpenAI(presetAt(t, "openai", f.srv.URL), "k", f.srv.Client())
	if _, err := c.Chat(context.Background(), Request{Messages: msgs("hi")}); err == nil || len(f.requests()) != 1 {
		t.Fatalf("err %v, %d requests", err, len(f.requests()))
	}
}

// TestOpenAIStreaming: deltas in order on the caller's goroutine, keep-
// alive comments skipped, the usage of the last chunk; the progress
// deadlines stream too.
func TestOpenAIStreaming(t *testing.T) {
	f := newFakeServer(t, sse(
		": keep-alive\n\n",
		`data: {"model":"m1","choices":[{"delta":{"role":"assistant"}}]}`+"\n\n",
		`data: {"choices":[{"delta":{"content":"Hel"}}]}`+"\n\n",
		`data: {"choices":[{"delta":{"content":"lo"},"finish_reason":"stop"}]}`+"\n\n",
		`data: {"choices":[],"usage":{"prompt_tokens":3,"completion_tokens":2,"total_tokens":5}}`+"\n\n",
		"data: [DONE]\n\n",
	))
	var deltas []string
	c := &Client{Backend: NewOpenAI(presetAt(t, "openai", f.srv.URL), "sk-test", f.srv.Client())}
	resp, err := c.Chat(context.Background(), Request{Messages: []Message{{Role: User, Content: "hi"}}, OnDelta: func(s string) { deltas = append(deltas, s) }})
	if err != nil {
		t.Fatal(err)
	}
	if resp.Text != "Hello" || strings.Join(deltas, "|") != "Hel|lo" || resp.Usage.TotalTokens != 5 || resp.Model != "m1" {
		t.Fatalf("resp %+v deltas %q", resp, deltas)
	}
	if b := f.requests()[0].Body; b["stream"] != true || b["stream_options"] == nil || b["model"] != "gpt-4.1-mini" {
		t.Fatalf("body %v", b)
	}
	if _, err := c.Chat(context.Background(), Request{Messages: []Message{{Role: User, Content: "hi"}}, FirstTokenTimeout: 1 << 30}); err != nil {
		t.Fatal(err)
	}
	if b := f.requests()[1].Body; b["stream"] != true {
		t.Fatalf("a request with a first-token deadline did not stream: %v", b)
	}
}

func TestOpenAIStreamingChoice(t *testing.T) {
	// Older LiteLLM versions number Claude's answer after its thinking block.
	single := sse(
		`data: {"choices":[{"index":0,"delta":{"reasoning_content":"Thinking"}}]}`+"\n\n",
		`data: {"choices":[{"index":1,"delta":{"content":"Hel"}}]}`+"\n\n",
		`data: {"choices":[{"index":1,"delta":{"content":"lo"},"finish_reason":"stop"}]}`+"\n\n",
		"data: [DONE]\n\n",
	)
	multiple := sse(
		`data: {"choices":[{"index":1,"delta":{"content":"Alternative"},"finish_reason":"length"}]}`+"\n\n",
		`data: {"choices":[{"index":0,"delta":{"content":"Hel"}},{"index":1,"delta":{"content":" tail"}}]}`+"\n\n",
		`data: {"choices":[{"index":0,"delta":{"content":"lo"},"finish_reason":"stop"},{"index":1,"delta":{},"finish_reason":"length"}]}`+"\n\n",
		"data: [DONE]\n\n",
	)
	for _, tc := range []struct {
		name          string
		preset, extra map[string]any
		reply         http.HandlerFunc
	}{
		{"default", nil, nil, single},
		{"one overrides preset", map[string]any{"n": 2}, map[string]any{"n": 1.0}, single},
		{"multiple in preset", map[string]any{"n": 2}, nil, multiple},
		{"multiple in extra body", nil, map[string]any{"n": 2.0}, multiple},
	} {
		t.Run(tc.name, func(t *testing.T) {
			f := newFakeServer(t, tc.reply)
			p := presetAt(t, "openai", f.srv.URL)
			p.ExtraBody, p.Generation.ExtraBody = tc.preset, tc.extra
			c := &Client{Backend: NewOpenAI(p, "sk-test", f.srv.Client())}
			var deltas []string
			resp, err := c.Chat(context.Background(), Request{Messages: msgs("hi"), OnDelta: func(s string) { deltas = append(deltas, s) }})
			if err != nil || resp.Text != "Hello" || resp.FinishReason != FinishStop || strings.Join(deltas, "|") != "Hel|lo" {
				t.Fatalf("resp %+v, deltas %q, err %v", resp, deltas, err)
			}
		})
	}
}

// A streamed refusal with a normal stop reason has the same error as a
// non-streamed refusal, and none of its explanation becomes answer text.
func TestOpenAIStreamingRefusal(t *testing.T) {
	f := newFakeServer(t,
		jsonReply(200, map[string]any{"choices": []any{map[string]any{
			"message": map[string]any{"content": nil, "refusal": "I cannot help."}, "finish_reason": "stop",
		}}}),
		sse(
			`data: {"choices":[{"index":0,"delta":{"refusal":"I cannot "}}]}`+"\n\n",
			`data: {"choices":[{"index":0,"delta":{"refusal":"help."},"finish_reason":"stop"}]}`+"\n\n",
			"data: [DONE]\n\n",
		),
	)
	c := &Client{Backend: NewOpenAI(presetAt(t, "openai", f.srv.URL), "sk-test", f.srv.Client())}
	_, plainErr := c.Chat(context.Background(), Request{Messages: msgs("hi")})
	var deltas []string
	resp, streamErr := c.Chat(context.Background(), Request{Messages: msgs("hi"), OnDelta: func(s string) { deltas = append(deltas, s) }})
	if Code(plainErr) != CodeFiltered || Code(streamErr) != CodeFiltered || resp.Text != "" || len(deltas) != 0 {
		t.Fatalf("plain %v, stream %v, resp %+v, deltas %q", plainErr, streamErr, resp, deltas)
	}
}

func TestOpenAIStreamingIgnoresOtherChoiceRefusal(t *testing.T) {
	f := newFakeServer(t, sse(
		`data: {"choices":[{"index":1,"delta":{"refusal":"I cannot help."}}]}`+"\n\n",
		`data: {"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}`+"\n\n",
		"data: [DONE]\n\n",
	))
	p := presetAt(t, "openai", f.srv.URL)
	p.ExtraBody = map[string]any{"n": 2}
	c := &Client{Backend: NewOpenAI(p, "sk-test", f.srv.Client())}
	_, err := c.Chat(context.Background(), Request{Messages: msgs("hi"), OnDelta: func(string) {}})
	if Code(err) != CodeEmpty {
		t.Fatalf("empty first choice: %v", err)
	}
}

// TestOpenAIRelaxed: parameters a server rejects are dropped, one at a
// time: stream_options, temperature, then the preset's thinking switch.
func TestOpenAIRelaxed(t *testing.T) {
	f := newFakeServer(t,
		jsonReply(400, map[string]any{"error": map[string]any{"message": "Unrecognized request argument: stream_options"}}),
		jsonReply(400, map[string]any{"error": map[string]any{"message": "Unsupported value: 'temperature' does not support 0.3"}}),
		jsonReply(400, map[string]any{"error": map[string]any{"message": "unknown parameter: thinking"}}),
		sse(`data: {"choices":[{"delta":{"content":"好的"},"finish_reason":"stop"}]}`+"\n\n", "data: [DONE]\n\n"),
	)
	c := &Client{Backend: NewOpenAI(presetAt(t, "deepseek", f.srv.URL), "sk-ds", f.srv.Client())}
	resp, err := c.Chat(context.Background(), Request{Messages: []Message{{Role: User, Content: "hi"}}, Temperature: ptr(0.3), OnDelta: func(string) {}})
	if err != nil || resp.Text != "好的" || !resp.Usage.Estimated {
		t.Fatalf("%v %+v", err, resp)
	}
	rs := f.requests()
	th, _ := rs[0].Body["thinking"].(map[string]any)
	if len(rs) != 4 || th["type"] != "disabled" || rs[0].Body["model"] != "deepseek-flash" {
		t.Fatalf("first request %+v", rs[0].Body)
	}
	if rs[1].Body["stream_options"] != nil || rs[2].Body["temperature"] != nil || rs[3].Body["thinking"] != nil {
		t.Fatalf("requests %+v", rs)
	}
	// Request fields win over ExtraBody's.
	p := presetAt(t, "deepseek", f.srv.URL)
	p.ExtraBody = map[string]any{"model": "evil"}
	if b := NewOpenAI(p, "k", nil).body(Request{}, "deepseek-flash", false, false, true); b["model"] != "deepseek-flash" {
		t.Errorf("ExtraBody overrode the model: %v", b["model"])
	}
}

// TestOpenAIStreamTruncated: a stream cut before [DONE] or a finish
// reason fails; text was streamed, so it is not retried.
func TestOpenAIStreamTruncated(t *testing.T) {
	f := newFakeServer(t, sse(`data: {"choices":[{"delta":{"content":"par"}}]}`+"\n\n"))
	c := &Client{Backend: NewOpenAI(presetAt(t, "openai", f.srv.URL), "sk", f.srv.Client()), Sleep: noSleep, Retry: RetryPolicy{MaxAttempts: 2}}
	_, err := c.Chat(context.Background(), Request{Messages: msgs("hi"), OnDelta: func(string) {}})
	if Code(err) != CodeNetwork || len(f.requests()) != 1 {
		t.Fatalf("err %v, %d requests", err, len(f.requests()))
	}
}

// TestOpenAIKeys: a service that needs a key sends nothing without one;
// a keyless server gets no Authorization header, and a key when one is
// saved.
func TestOpenAIKeys(t *testing.T) {
	f := newFakeServer(t, jsonReply(200, oaText("x")))
	if _, err := NewOpenAI(presetAt(t, "openai", f.srv.URL), " ", f.srv.Client()).Chat(context.Background(), Request{Messages: msgs("x")}); Code(err) != CodeNoKey {
		t.Fatalf("no key: %v", err)
	}
	p, err := ProviderConfig{ID: Custom, BaseURL: f.srv.URL + "/v1/chat/completions/", Model: "qwen"}.Resolve()
	if err != nil || p.BaseURL != f.srv.URL+"/v1" {
		t.Fatalf("custom: %v %q", err, p.BaseURL)
	}
	for _, key := range []string{"", "lm-key"} {
		if _, err := NewOpenAI(p, key, f.srv.Client()).Chat(context.Background(), Request{Messages: msgs("x")}); err != nil {
			t.Fatal(err)
		}
	}
	rs := f.requests()
	if len(rs) != 2 || rs[0].Header.Get("Authorization") != "" || rs[1].Header.Get("Authorization") != "Bearer lm-key" || rs[0].Body["model"] != "qwen" {
		t.Fatalf("requests %+v", rs)
	}
}

// TestOpenAIErrorsHideKey: a server that quotes the key in an error (a
// rejection, a body that is not JSON, a stream event that is not JSON) gets
// it blanked out of the error, also when the quote is long enough for the
// detail's clip (300 or 200 bytes) to cut the key in two.
func TestOpenAIErrorsHideKey(t *testing.T) {
	const key = "sk-secret-4242-0123456789abcdefghijklmnopqrstuvwxyz"
	for _, long := range []bool{false, true} {
		pad := func(n int) string { // puts the key 10 bytes before the clip
			if !long {
				return ""
			}
			return strings.Repeat("x", n)
		}
		for name, h := range map[string]http.HandlerFunc{
			"400":    jsonReply(400, map[string]any{"error": map[string]any{"message": pad(256) + "bad header: Authorization: Bearer " + key}}),
			"body":   func(w http.ResponseWriter, r *http.Request) { fmt.Fprint(w, "<html>"+pad(179)+"echo "+key+"</html>") },
			"stream": sse("data: " + pad(181) + "rejected " + key + "\n\n"),
		} {
			f := newFakeServer(t, h)
			req := Request{Messages: msgs("x")}
			if name == "stream" {
				req.OnDelta = func(string) {}
			}
			_, err := NewOpenAI(presetAt(t, "openai", f.srv.URL), key, f.srv.Client()).Chat(context.Background(), req)
			if err == nil || strings.Contains(err.Error(), key[:12]) || !strings.Contains(err.Error(), "[key]") {
				t.Errorf("%s (long %v): %v", name, long, err)
			}
		}
	}
}

// TestResolveAddress: API-key services accept HTTP, sign-in tokens only
// use remote HTTPS, and URLs cannot contain credentials.
func TestResolveAddress(t *testing.T) {
	for base, ok := range map[string]bool{
		"":                                           true, // the preset's
		"https://example.com/v1":                     true,
		"http://localhost:11434/v1":                  true,
		"http://127.0.0.1:8080/v1":                   true,
		"http://[::1]:8080/v1":                       true,
		"http://example.com/v1":                      true,
		"http://192.168.1.5:11434/v1":                true,
		"http://user:pass@example.com/v1":            false,
		"https://user:pass@example.com/v1":           false,
		"ftp://example.com/v1":                       false,
		"example.com/v1":                             false,
		"https://api.openai.com/v1/":                 true,
		"https://api.openai.com/v1/chat/completions": true,
	} {
		_, err := ProviderConfig{ID: "openai", BaseURL: base}.Resolve()
		if (err == nil) != ok {
			t.Errorf("%q: %v", base, err)
		}
	}
	if _, err := (ProviderConfig{ID: Custom}).Resolve(); Code(err) != CodeConfig {
		t.Errorf("custom without an address: %v", err)
	}
	if _, err := (ProviderConfig{ID: "codex", BaseURL: "http://example.com/backend-api/codex"}).Resolve(); Code(err) != CodeConfig {
		t.Errorf("sign-in token over remote HTTP: %v", err)
	}
	if _, err := (ProviderConfig{ID: "nope"}).Resolve(); Code(err) != CodeUnknown {
		t.Errorf("unknown preset: %v", err)
	}
	for _, p := range Presets() {
		if p.ID != Custom && p.BaseURL == "" || p.Name == "" {
			t.Errorf("preset %+v", p)
		}
		if _, err := (ProviderConfig{ID: p.ID, BaseURL: "https://example.com/v1"}).Resolve(); err != nil {
			t.Errorf("%s: %v", p.ID, err)
		}
	}
}

func TestOpenAIJSONModes(t *testing.T) {
	schema := Object(map[string]*Schema{"a": String()}, "a")
	schema.Name = "thing"
	for _, mode := range []JSONMode{JSONSchemaMode, JSONObjectMode, JSONPromptMode} {
		f := newFakeServer(t, jsonReply(200, oaText(`{"a":"x"}`)))
		p := presetAt(t, "openai", f.srv.URL)
		p.JSONMode = mode
		c := &Client{Backend: NewOpenAI(p, "sk", f.srv.Client())}
		var out struct{ A string }
		if _, err := c.JSON(context.Background(), Request{Messages: msgs("x"), Schema: schema}, &out, 0); err != nil || out.A != "x" {
			t.Fatalf("%s: %v %+v", mode, err, out)
		}
		b := f.requests()[0].Body
		rf, _ := b["response_format"].(map[string]any)
		sys := b["messages"].([]any)[0].(map[string]any)
		switch mode {
		case JSONSchemaMode:
			if rf["type"] != "json_schema" || rf["json_schema"].(map[string]any)["name"] != "thing" || strings.Contains(sys["content"].(string), "JSON Schema") {
				t.Fatalf("schema mode body %v", b)
			}
		case JSONObjectMode:
			if rf["type"] != "json_object" || !strings.Contains(sys["content"].(string), `"required":["a"]`) {
				t.Fatalf("object mode body %v", b)
			}
		case JSONPromptMode:
			if rf != nil || sys["role"] != "system" || !strings.Contains(sys["content"].(string), "JSON Schema") {
				t.Fatalf("prompt mode body %v", b)
			}
		}
	}
}

// TestProbe: a reply cut short (even empty) proves the key and the
// model; a refusal carries its code and the server's detail.
func TestProbe(t *testing.T) {
	f := newFakeServer(t, jsonReply(200, map[string]any{"choices": []any{map[string]any{"message": map[string]any{"content": ""}, "finish_reason": "length"}}}))
	if d, err := Probe(context.Background(), NewOpenAI(presetAt(t, "deepseek", f.srv.URL), "sk", f.srv.Client())); err != nil || d < 0 {
		t.Fatalf("length: %v %v", d, err)
	}
	if r := f.requests()[0]; r.Body["max_tokens"] != float64(8) || r.Body["stream"] != nil {
		t.Errorf("probe body %+v", r.Body)
	}
	for _, tc := range []struct {
		status int
		msg    string
		code   string
	}{
		{401, "Authentication Fails, Your api key is invalid", CodeAuth},
		{400, "Model Not Exist", CodeModelNotFound},
		{422, "Invalid max_tokens value", CodeBadRequest},
	} {
		f := newFakeServer(t, jsonReply(tc.status, map[string]any{"error": map[string]any{"message": tc.msg}}))
		_, err := Probe(context.Background(), NewOpenAI(presetAt(t, "deepseek", f.srv.URL), "sk", f.srv.Client()))
		if Code(err) != tc.code {
			t.Errorf("%d %q: %v", tc.status, tc.msg, err)
		}
		if e, _ := err.(*Error); tc.code == CodeBadRequest && (e == nil || e.Params["detail"] == "") {
			t.Errorf("no detail: %v", err)
		}
	}
}

// TestConnect: the chat after Connect uses the connection it opened, with
// a request that carries no key and follows no redirect.
func TestConnect(t *testing.T) {
	var from []string
	f := newFakeServer(t,
		func(w http.ResponseWriter, r *http.Request) {
			from = append(from, r.RemoteAddr)
			http.Redirect(w, r, "/docs", http.StatusFound)
		},
		func(w http.ResponseWriter, r *http.Request) {
			from = append(from, r.RemoteAddr)
			jsonReply(200, oaText("hi"))(w, r)
		})
	c := &Client{Backend: NewOpenAI(Preset{ID: "x", BaseURL: f.srv.URL + "/v1", DefaultModel: "m"}, "sk-secret", f.srv.Client())}
	if err := c.Connect(context.Background()); err != nil {
		t.Fatal(err)
	}
	if _, err := c.Chat(context.Background(), Request{Messages: []Message{{Role: User, Content: "hello"}}}); err != nil {
		t.Fatal(err)
	}
	reqs := f.requests()
	if len(reqs) != 2 || reqs[0].Path != "/v1" || reqs[0].Header.Get("Authorization") != "" {
		t.Fatalf("requests %+v", reqs)
	}
	if from[0] != from[1] {
		t.Errorf("the chat came from %s, Connect from %s", from[1], from[0])
	}
}

// TestConnectSignIn: nothing is sent to a service one signs in to.
func TestConnectSignIn(t *testing.T) {
	f := newFakeServer(t, jsonReply(200, oaText("hi")))
	if err := NewOpenAI(Preset{ID: "x", BaseURL: f.srv.URL, SignIn: true}, "", f.srv.Client()).Connect(context.Background()); err != nil {
		t.Fatal(err)
	}
	if reqs := f.requests(); len(reqs) != 0 {
		t.Errorf("requests %+v", reqs)
	}
}

// TestOpenAIRelaxReasoningEffort: a server without the reasoning_effort
// field gets the request retried without it (revert: the error stands).
func TestOpenAIRelaxReasoningEffort(t *testing.T) {
	f := newFakeServer(t,
		jsonReply(400, map[string]any{"error": map[string]any{"message": "Unsupported parameter: reasoning_effort"}}),
		jsonReply(200, map[string]any{"choices": []any{map[string]any{"message": map[string]any{"content": "done"}, "finish_reason": "stop"}}}),
	)
	c := &Client{Backend: NewOpenAI(presetAt(t, "deepseek", f.srv.URL), "sk-ds", f.srv.Client())}
	resp, err := c.Chat(context.Background(), Request{Messages: []Message{{Role: User, Content: "hi"}}, Thinking: &Thinking{Mode: ThinkEffort, Effort: "low"}})
	if err != nil || resp.Text != "done" {
		t.Fatalf("%v %+v", err, resp)
	}
	rs := f.requests()
	if len(rs) != 2 || rs[0].Body["reasoning_effort"] != "low" {
		t.Fatalf("first request %+v", rs[0].Body)
	}
	if rs[1].Body["reasoning_effort"] != nil {
		t.Fatalf("retry kept reasoning_effort: %+v", rs[1].Body)
	}
	if resp.Effort != "" {
		t.Errorf("Effort %q, want none: the retry sent none", resp.Effort)
	}
}

// TestOpenAIEffortOff: a preset that turns thinking off without
// reasoning_effort (DeepSeek's thinking disabled) reports "off", not an
// empty effort that reads as the model's default.
func TestOpenAIEffortOff(t *testing.T) {
	f := newFakeServer(t, jsonReply(200, oaText("ok")))
	p, err := ProviderConfig{ID: Custom, BaseURL: f.srv.URL + "/v1", Model: "m"}.Resolve()
	if err != nil {
		t.Fatal(err)
	}
	p.ExtraBody = map[string]any{"thinking": map[string]any{"type": "disabled"}}
	c := &Client{Backend: NewOpenAI(p, "k", f.srv.Client())}
	resp, err := c.Chat(context.Background(), Request{Messages: []Message{{Role: User, Content: "hi"}}, Thinking: &Thinking{Mode: ThinkEffort, Effort: "low", Cap: true}})
	if err != nil {
		t.Fatal(err)
	}
	if body := f.requests()[0].Body; body["reasoning_effort"] != nil || body["thinking"] == nil || resp.Effort != "off" {
		t.Errorf("sent %v, Effort %q", body, resp.Effort)
	}
}

// TestOpenAIEffortSent: the response names the reasoning_effort that went
// out, the preset's "none" where it caps the request's "low".
func TestOpenAIEffortSent(t *testing.T) {
	f := newFakeServer(t, jsonReply(200, oaText("ok")))
	p, err := ProviderConfig{ID: Custom, BaseURL: f.srv.URL + "/v1", Model: "m", Generation: Generation{Thinking: Thinking{Mode: ThinkEffort, Effort: "none"}}}.Resolve()
	if err != nil {
		t.Fatal(err)
	}
	c := &Client{Backend: NewOpenAI(p, "k", f.srv.Client())}
	resp, err := c.Chat(context.Background(), Request{Messages: []Message{{Role: User, Content: "hi"}}, Thinking: &Thinking{Mode: ThinkEffort, Effort: "low", Cap: true}})
	if err != nil {
		t.Fatal(err)
	}
	if got := f.requests()[0].Body["reasoning_effort"]; got != "none" || resp.Effort != "none" {
		t.Errorf("sent %v, Effort %q", got, resp.Effort)
	}
}

// TestOpenAIRelaxThinkingFields: rejected thinking fields written by
// applyThinking are dropped on retry across Chat Completions, Responses,
// and Messages APIs, and a rejection when none was sent does not retry.
func TestOpenAIRelaxThinkingFields(t *testing.T) {
	okResponses := jsonReply(200, map[string]any{
		"model":  "gpt-4.1-mini",
		"status": "completed",
		"output": []any{map[string]any{"type": "message", "content": []any{map[string]any{"type": "output_text", "text": "ok"}}}},
	})
	okMessages := jsonReply(200, map[string]any{
		"model":       "claude-haiku-5-5",
		"stop_reason": "end_turn",
		"content":     []any{map[string]any{"type": "text", "text": "ok"}},
	})
	for _, tc := range []struct {
		name, id, api, model string
		thinking             Thinking
		reject               string
		ok                   http.HandlerFunc
		checkFirst           func(t *testing.T, b map[string]any)
		checkRetry           func(t *testing.T, b map[string]any)
	}{
		{
			name: "responses reasoning.effort", id: "openai", api: APIResponses, model: "gpt-4.1-mini",
			thinking: Thinking{Mode: ThinkEffort, Effort: "high"},
			reject:   "Unsupported parameter: 'reasoning.effort' is not supported with this model.",
			ok:       okResponses,
			checkFirst: func(t *testing.T, b map[string]any) {
				if r, _ := b["reasoning"].(map[string]any); r["effort"] != "high" {
					t.Fatalf("first body %v", b)
				}
			},
			checkRetry: func(t *testing.T, b map[string]any) {
				if b["reasoning"] != nil || b["reasoning_effort"] != nil {
					t.Fatalf("retry kept reasoning: %v", b)
				}
			},
		},
		{
			name: "messages thinking budget", id: "anthropic", api: APIMessages, model: "claude-haiku-5-5",
			thinking: Thinking{Mode: ThinkBudget, Budget: 2048},
			reject:   "thinking is not supported for this model",
			ok:       okMessages,
			checkFirst: func(t *testing.T, b map[string]any) {
				if b["thinking"] == nil || b["max_tokens"] != float64(messagesMaxTokens+2048) {
					t.Fatalf("first body %v", b)
				}
			},
			checkRetry: func(t *testing.T, b map[string]any) {
				if b["thinking"] != nil || b["max_tokens"] != float64(messagesMaxTokens) {
					t.Fatalf("retry kept thinking or inflated max_tokens: %v", b)
				}
			},
		},
		{
			name: "dashscope thinking_budget", id: "dashscope", model: "qwen-plus",
			thinking: Thinking{Mode: ThinkBudget, Budget: 500},
			reject:   "unknown parameter: thinking_budget",
			ok:       jsonReply(200, oaText("ok")),
			checkFirst: func(t *testing.T, b map[string]any) {
				if b["enable_thinking"] != true || b["thinking_budget"] != 500.0 {
					t.Fatalf("first body %v", b)
				}
			},
			checkRetry: func(t *testing.T, b map[string]any) {
				if b["enable_thinking"] != nil || b["thinking_budget"] != nil || b["thinking"] != nil {
					t.Fatalf("retry kept thinking fields: %v", b)
				}
			},
		},
		{
			name: "openrouter reasoning", id: "openrouter", model: "x/y",
			thinking: Thinking{Mode: ThinkEffort, Effort: "high"},
			reject:   "Unsupported parameter: reasoning",
			ok:       jsonReply(200, oaText("ok")),
			checkFirst: func(t *testing.T, b map[string]any) {
				if b["reasoning"] == nil {
					t.Fatalf("first body %v", b)
				}
			},
			checkRetry: func(t *testing.T, b map[string]any) {
				if b["reasoning"] != nil {
					t.Fatalf("retry kept reasoning: %v", b)
				}
			},
		},
		{
			name: "gemini thinking level", id: "gemini", model: "gemini-3.5-flash-lite",
			reject: "Thinking level MINIMAL is not supported for this model",
			ok:     jsonReply(200, oaText("ok")),
			checkFirst: func(t *testing.T, b map[string]any) {
				if b["reasoning_effort"] != "minimal" {
					t.Fatalf("first body %v", b)
				}
			},
			checkRetry: func(t *testing.T, b map[string]any) {
				if b["reasoning_effort"] != nil {
					t.Fatalf("retry kept reasoning_effort: %v", b)
				}
			},
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			f := newFakeServer(t, jsonReply(400, map[string]any{"error": map[string]any{"message": tc.reject}}), tc.ok)
			p := presetAt(t, tc.id, f.srv.URL)
			p.API = tc.api
			p.DefaultModel = tc.model
			p.Generation.Thinking = tc.thinking
			resp, err := NewOpenAI(p, "k", f.srv.Client()).Chat(context.Background(), Request{Messages: msgs("hi")})
			if err != nil || resp.Text != "ok" || resp.Effort != "" {
				t.Fatalf("resp %+v, err %v", resp, err)
			}
			rs := f.requests()
			if len(rs) != 2 {
				t.Fatalf("requests %d, want 2", len(rs))
			}
			tc.checkFirst(t, rs[0].Body)
			tc.checkRetry(t, rs[1].Body)
		})
	}

	// No retry when the body carries no thinking field.
	f := newFakeServer(t, jsonReply(400, map[string]any{"error": map[string]any{"message": "Unsupported parameter: reasoning_effort"}}))
	p := presetAt(t, "openai", f.srv.URL)
	if _, err := NewOpenAI(p, "k", f.srv.Client()).Chat(context.Background(), Request{Messages: msgs("hi")}); Code(err) != CodeBadRequest {
		t.Fatalf("err %v, want CodeBadRequest", err)
	}
	if len(f.requests()) != 1 {
		t.Fatalf("retried without a thinking field: %d requests", len(f.requests()))
	}
}

// TestOpenAIEffortFromSent: Response.Effort reflects what the request body
// actually sent across Responses, OpenRouter, always-thinking Claude, and
// StepFun.
func TestOpenAIEffortFromSent(t *testing.T) {
	okResponses := jsonReply(200, map[string]any{
		"model":  "gpt-5-mini",
		"status": "completed",
		"output": []any{map[string]any{"type": "message", "content": []any{map[string]any{"type": "output_text", "text": "ok"}}}},
	})
	for _, tc := range []struct {
		name, id, api, model string
		thinking             Thinking
		ok                   http.HandlerFunc
		want                 string
	}{
		{"responses effort", "openai", APIResponses, "gpt-5-mini", Thinking{Mode: ThinkEffort, Effort: "high"}, okResponses, "high"},
		{"openrouter effort", "openrouter", "", "x/y", Thinking{Mode: ThinkEffort, Effort: "medium"}, jsonReply(200, oaText("ok")), "medium"},
		{"openrouter off", "openrouter", "", "x/y", Thinking{Mode: ThinkOff}, jsonReply(200, oaText("ok")), "off"},
		{"claude opus always thinks", "anthropic", "", "claude-opus-5-5", Thinking{Mode: ThinkOff}, jsonReply(200, oaText("ok")), ""},
		{"claude sonnet between_tools", "anthropic", "", "claude-sonnet-5-5", Thinking{Mode: ThinkOff}, jsonReply(200, oaText("ok")), "off"},
		{"stepfun off sends nothing", "stepfun", "", "step-3.5-flash", Thinking{Mode: ThinkOff}, jsonReply(200, oaText("ok")), ""},
	} {
		t.Run(tc.name, func(t *testing.T) {
			f := newFakeServer(t, tc.ok)
			p := presetAt(t, tc.id, f.srv.URL)
			p.API = tc.api
			p.DefaultModel = tc.model
			p.Generation.Thinking = tc.thinking
			resp, err := NewOpenAI(p, "k", f.srv.Client()).Chat(context.Background(), Request{Messages: msgs("hi")})
			if err != nil {
				t.Fatal(err)
			}
			if resp.Effort != tc.want {
				t.Errorf("Effort = %q, want %q (body %v)", resp.Effort, tc.want, f.requests()[0].Body)
			}
		})
	}
}

func TestOpenRouterReportedCost(t *testing.T) {
	reply := oaText("hola")
	reply["usage"] = map[string]any{"cost": 0.012}
	empty := map[string]any{"model": "openai/gpt-6-luna", "usage": reply["usage"]}
	f := newFakeServer(t, jsonReply(200, reply), jsonReply(200, empty))
	c := &Client{Backend: NewOpenAI(presetAt(t, "openrouter", f.srv.URL), "sk-test", f.srv.Client())}
	resp, err := c.Chat(context.Background(), Request{Model: "test", Messages: msgs("hi")})
	if err != nil || resp.Usage.ReportedUSD == nil || *resp.Usage.ReportedUSD != .012 {
		t.Fatalf("usage %+v, err %v", resp.Usage, err)
	}
	resp, err = c.Chat(context.Background(), Request{Model: "test", Messages: msgs("hi")})
	if Code(err) != CodeBadResponse || resp.Model != "openai/gpt-6-luna" || resp.Usage.ReportedUSD == nil || *resp.Usage.ReportedUSD != .012 {
		t.Fatalf("missing choices: %+v, %v", resp, err)
	}
}

func TestDeepSeekCacheUsage(t *testing.T) {
	reply := oaText("hola")
	reply["usage"] = map[string]any{"prompt_tokens": 120, "prompt_cache_hit_tokens": 100, "completion_tokens": 5, "cost": map[string]any{"credits": 20}}
	f := newFakeServer(t, jsonReply(200, reply))
	c := &Client{Backend: NewOpenAI(presetAt(t, "deepseek", f.srv.URL), "sk-test", f.srv.Client())}
	resp, err := c.Chat(context.Background(), Request{Model: "deepseek-flash", Messages: msgs("hi")})
	if err != nil || resp.Usage.CachedTokens != 100 || resp.Usage.TotalTokens != 125 || resp.Usage.ReportedUSD != nil || resp.RequestedModel != "deepseek-flash" {
		t.Fatalf("response %+v, err %v", resp, err)
	}
}
