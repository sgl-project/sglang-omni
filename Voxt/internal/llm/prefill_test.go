package llm

import (
	"context"
	"net/http"
	"testing"
)

// prefillOnly is a server's answer to a prefill-only request: no text, no
// completion tokens, its prompt partly from the cache.
func prefillOnly() map[string]any {
	return map[string]any{
		"model":   "m",
		"choices": []any{map[string]any{"message": map[string]any{"role": "assistant", "content": ""}, "finish_reason": "length"}},
		"usage": map[string]any{"prompt_tokens": 900, "completion_tokens": 0, "total_tokens": 900,
			"prompt_tokens_details": map[string]any{"cached_tokens": 768}},
	}
}

// TestPrefillPromptSendsMaxTokensZero: a prefill is the chat request with
// max_tokens 0 (whatever field the preset limits output with), not
// streamed, with the preset's Extra Body as the chat sends it.
func TestPrefillPromptSendsMaxTokensZero(t *testing.T) {
	f := newFakeServer(t, jsonReply(200, prefillOnly()))
	p := presetAt(t, "custom", f.srv.URL)
	p.DefaultModel, p.MaxTokensField = "m", "max_completion_tokens"
	p.ExtraBody = map[string]any{"chat_template_kwargs": map[string]any{"thinking": false}}
	o := NewOpenAI(p, "k", nil)
	req := Request{Messages: []Message{{Role: System, Content: "rules"}, {Role: User, Content: "<input>\nhello\n</input>"}}, MaxTokens: 512}
	usage, err := o.PrefillPrompt(context.Background(), req)
	if err != nil {
		t.Fatal(err)
	}
	if usage.PromptTokens != 900 || usage.CachedTokens != 768 {
		t.Errorf("usage %+v", usage)
	}
	body := f.requests()[0].Body
	if body["max_tokens"] != float64(0) || body["max_completion_tokens"] != nil || body["stream"] != nil {
		t.Errorf("body %v: want max_tokens 0 and nothing else limiting it, not streamed", body)
	}
	if body["chat_template_kwargs"] == nil {
		t.Errorf("the Extra Body is not sent: the prompt would render differently from the chat's")
	}
	msgs, _ := body["messages"].([]any)
	if len(msgs) != 2 {
		t.Errorf("messages %v, want the request's", msgs)
	}
}

// TestPrefillPromptAnswered: a server that answers a prefill-only request
// cannot prefill.
func TestPrefillPromptAnswered(t *testing.T) {
	f := newFakeServer(t, jsonReply(200, oaText("Hello")))
	p := presetAt(t, "custom", f.srv.URL)
	p.DefaultModel = "m"
	_, err := NewOpenAI(p, "k", nil).PrefillPrompt(context.Background(), Request{Messages: []Message{{Role: User, Content: "hi"}}})
	if Code(err) != CodeUnsupported {
		t.Errorf("err %v, want %s", err, CodeUnsupported)
	}
}

// TestCheckPrefill: answered nothing is ok; answered anyway or refused
// as a bad request is not ok; a server error cannot tell; the Messages API
// is not asked.
func TestCheckPrefill(t *testing.T) {
	for _, c := range []struct {
		name    string
		reply   http.HandlerFunc
		ok, err bool
	}{
		{"reads", jsonReply(200, prefillOnly()), true, false},
		{"answers", jsonReply(200, oaText("ok")), false, false},
		{"refuses", jsonReply(400, map[string]any{"error": map[string]any{"message": "max_tokens must be at least 1"}}), false, false},
		{"down", jsonReply(503, map[string]any{"error": map[string]any{"message": "busy"}}), false, true},
	} {
		t.Run(c.name, func(t *testing.T) {
			f := newFakeServer(t, c.reply)
			p := presetAt(t, "custom", f.srv.URL)
			p.DefaultModel = "m"
			ok, err := CheckPrefill(context.Background(), NewOpenAI(p, "k", nil))
			if ok != c.ok || (err != nil) != c.err {
				t.Errorf("ok %v err %v, want ok %v, an error %v", ok, err, c.ok, c.err)
			}
		})
	}
	f := newFakeServer(t, jsonReply(200, prefillOnly()))
	p := presetAt(t, "custom", f.srv.URL)
	p.DefaultModel, p.API = "m", APIMessages
	o := NewOpenAI(p, "k", nil)
	if ok, err := CheckPrefill(context.Background(), o); ok || err != nil || o.CanPrefillPrompt() || len(f.requests()) != 0 {
		t.Errorf("the Messages API: ok %v err %v, %d requests; want not ok without a request", ok, err, len(f.requests()))
	}
	c := &Client{Backend: o}
	if _, err := c.PrefillPrompt(context.Background(), Request{}); c.CanPrefillPrompt() || Code(err) != CodeUnsupported {
		t.Errorf("the client passes a prefill to a backend that cannot send one: %v", err)
	}
}
