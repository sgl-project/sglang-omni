package llm

import (
	"context"
	"reflect"
	"strings"
	"testing"
)

// TestOutputPerInput: a clean-up's or a translation's output limit is the
// ratio times the last user message's tokens, at least minOutputTokens; a
// smaller limit the request or the settings already set wins; no ratio
// sets no limit. A rewrite, whose answer outgrows its instruction, and a
// model that thinks, whose thinking counts in the output, get none.
func TestOutputPerInput(t *testing.T) {
	long := strings.Repeat("word ", 400) // 2000 bytes: 500 tokens
	clean := func(text string) Request { return Request{Messages: msgs(text), Skill: SkillTranscribeEnhance} }
	for _, c := range []struct {
		name string
		g    Generation
		req  Request
		want any
	}{
		{"off", Generation{}, clean(long), nil},
		{"ratio", Generation{OutputPerInput: 1.5}, clean(long), 750.0},
		{"translation", Generation{OutputPerInput: 1.5}, Request{Messages: msgs(long), Skill: SkillTranslateText}, 750.0},
		{"short input", Generation{OutputPerInput: 1.5}, clean("hi"), float64(minOutputTokens)},
		{"smaller setting wins", Generation{OutputPerInput: 1.5, MaxOutputTokens: ptr(200)}, clean(long), 200.0},
		{"larger setting loses", Generation{OutputPerInput: 1.5, MaxOutputTokens: ptr(4000)}, clean(long), 750.0},
		{"rewrite", Generation{OutputPerInput: 1.5}, Request{Messages: msgs("write a long email"), Skill: SkillRewrite}, nil},
		{"thinking service", Generation{OutputPerInput: 1.5, Thinking: Thinking{Mode: ThinkOn}}, clean(long), nil},
		{"thinking request", Generation{OutputPerInput: 1.5}, Request{Messages: msgs(long), Skill: SkillTranscribeEnhance, Thinking: &Thinking{Mode: ThinkEffort, Effort: "high"}}, nil},
	} {
		if got := bodyFor(t, Custom, "m", c.g, c.req)["max_tokens"]; got != c.want {
			t.Errorf("%s: max_tokens %v, want %v", c.name, got, c.want)
		}
	}
	if got := bodyFor(t, "gemini", "gemini-3.5-flash-lite", Generation{OutputPerInput: 1.5}, clean(long))["max_tokens"]; got != 750.0 {
		t.Errorf("gemini minimal default: max_tokens %v, want 750", got)
	}
	if got := bodyFor(t, "xai", "grok-4.6", Generation{OutputPerInput: 1.5, Thinking: Thinking{Mode: ThinkEffort, Effort: "none"}}, clean(long))["max_tokens"]; got != nil {
		t.Errorf("Grok 4.6 still thinks: max_tokens %v, want nil", got)
	}
	if got := bodyFor(t, "xai", "grok-4.3", Generation{OutputPerInput: 1.5, Thinking: Thinking{Mode: ThinkEffort, Effort: "none"}}, clean(long))["max_tokens"]; got != 750.0 {
		t.Errorf("Grok 4.3 can turn thinking off: max_tokens %v, want 750", got)
	}
	for _, c := range []struct {
		thinking Thinking
		override any
		want     any
	}{
		{Thinking{Mode: ThinkDefault}, "none", 750.0},
		{Thinking{Mode: ThinkEffort, Effort: "none"}, "low", nil},
		{Thinking{Mode: ThinkEffort, Effort: "none"}, nil, nil},
	} {
		g := Generation{OutputPerInput: 1.5, Thinking: c.thinking, ExtraBody: map[string]any{"reasoning_effort": c.override}}
		b := bodyFor(t, "xai", "grok-4.3", g, clean(long))
		effort, sent := b["reasoning_effort"]
		if sent != (c.override != nil) || effort != c.override || b["max_tokens"] != c.want {
			t.Errorf("Grok 4.3 ExtraBody %v: want max_tokens %v, got %s", c.override, c.want, js(b))
		}
	}
	if got := bodyFor(t, "gemini", "gemini-4-neon", Generation{OutputPerInput: 1.5}, clean(long))["max_tokens"]; got != nil {
		t.Errorf("gemini low default thinks: max_tokens %v, want nil", got)
	}
}

// TestWarmUpPrefill: with the service's warm-up on, Prefill sends the
// request's messages for one output token; off, it sends nothing and the
// client says it cannot prefill, so a session does not build the request.
func TestWarmUpPrefill(t *testing.T) {
	req := Request{Model: "m", Messages: []Message{{Role: System, Content: "Clean up the text."}, {Role: User, Content: "<text></text>"}}}
	for _, on := range []bool{true, false} {
		f := newFakeServer(t, jsonReply(200, oaText("x")))
		p := presetAt(t, Custom, f.srv.URL)
		p.Generation.WarmUp = on
		c := &Client{Backend: NewOpenAI(p, "k", f.srv.Client())}
		if c.CanPrefill() != on {
			t.Fatalf("warm-up %t: CanPrefill %t", on, c.CanPrefill())
		}
		if err := c.Prefill(context.Background(), req); err != nil {
			t.Fatalf("warm-up %t: %v", on, err)
		}
		got := f.requests()
		if !on {
			if len(got) != 0 {
				t.Fatalf("warm-up off sent %d requests", len(got))
			}
			continue
		}
		if len(got) != 1 || got[0].Body["max_tokens"] != 1.0 {
			t.Fatalf("warm-up requests %+v", got)
		}
		var sent []map[string]any
		for _, m := range got[0].Body["messages"].([]any) {
			sent = append(sent, m.(map[string]any))
		}
		want := []map[string]any{{"role": "system", "content": "Clean up the text."}, {"role": "user", "content": "<text></text>"}}
		if !reflect.DeepEqual(sent, want) {
			t.Fatalf("warm-up messages %v", sent)
		}
	}
}
