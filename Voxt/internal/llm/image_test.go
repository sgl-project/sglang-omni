package llm

import (
	"context"
	"encoding/json"
	"strings"
	"testing"
)

// TestImagesGoWithLastUserMessage: Request.Images become the last user
// message's image parts, one per picture, in the chat completions' and
// the Responses API's format; the other messages stay text.
func TestImagesGoWithLastUserMessage(t *testing.T) {
	msgs := []Message{{Role: System, Content: "sys"}, {Role: User, Content: "one"}, {Role: Assistant, Content: "ok"}, {Role: User, Content: "two"}}
	jpegs := [][]byte{{0xff, 0xd8, 'a', 0xff, 0xd9}, {0xff, 0xd8, 'b', 0xff, 0xd9}}
	urls := []string{"data:image/jpeg;base64,/9hh/9k=", "data:image/jpeg;base64,/9hi/9k="}

	f := newFakeServer(t, jsonReply(200, oaText("x")))
	if _, err := NewOpenAI(presetAt(t, "openai", f.srv.URL), "sk", f.srv.Client()).Chat(context.Background(), Request{Messages: msgs, Images: jpegs}); err != nil {
		t.Fatal(err)
	}
	got, _ := json.Marshal(f.requests()[0].Body["messages"])
	want := `[{"content":"sys","role":"system"},{"content":"one","role":"user"},{"content":"ok","role":"assistant"},` +
		`{"content":[{"text":"two","type":"text"},{"image_url":{"url":"` + urls[0] + `"},"type":"image_url"},{"image_url":{"url":"` + urls[1] + `"},"type":"image_url"}],"role":"user"}]`
	if string(got) != want {
		t.Errorf("chat messages\n got %s\nwant %s", got, want)
	}

	f = newFakeServer(t, jsonReply(200, rsObject("completed", []any{rsMessage(rsTextPart("ok"))}, rsUsed, nil, nil)))
	if _, err := NewOpenAI(rsPreset(t, "openai", f.srv.URL), "sk", f.srv.Client()).Chat(context.Background(), Request{Messages: msgs, Images: jpegs}); err != nil {
		t.Fatal(err)
	}
	b := f.requests()[0].Body
	got, _ = json.Marshal(b["input"])
	want = `[{"content":"one","role":"user"},{"content":"ok","role":"assistant"},` +
		`{"content":[{"text":"two","type":"input_text"},{"image_url":"` + urls[0] + `","type":"input_image"},{"image_url":"` + urls[1] + `","type":"input_image"}],"role":"user"}]`
	if string(got) != want || b["instructions"] != "sys" {
		t.Errorf("responses input\n got %s\nwant %s (instructions %v)", got, want, b["instructions"])
	}
}

// TestImagesRefusedSendsText: a model that takes no images refuses the
// request; it is sent again, once, with the text alone, and answers.
func TestImagesRefusedSendsText(t *testing.T) {
	f := newFakeServer(t,
		jsonReply(400, map[string]any{"error": map[string]any{"message": "Invalid content type. image_url is only supported by certain models."}}),
		jsonReply(200, oaText("fine")),
	)
	c := &Client{Backend: NewOpenAI(presetAt(t, "openai", f.srv.URL), "sk", f.srv.Client())}
	resp, err := c.Chat(context.Background(), Request{Messages: msgs("hi"), Images: [][]byte{{0xff, 0xd8}}})
	if err != nil || resp.Text != "fine" || !resp.ImagesDropped {
		t.Fatalf("%v %+v", err, resp)
	}
	rs := f.requests()
	if len(rs) != 2 {
		t.Fatalf("%d requests", len(rs))
	}
	if _, parts := rs[0].Body["messages"].([]any)[0].(map[string]any)["content"].([]any); !parts {
		t.Errorf("first request without the image: %v", rs[0].Body["messages"])
	}
	if got, _ := json.Marshal(rs[1].Body["messages"]); string(got) != `[{"content":"hi","role":"user"}]` {
		t.Errorf("second request %s", got)
	}
}

// TestImagesRequiredRefused: required images (the Rewrite box's, the
// user's own) are never dropped silently: a refusal is the request's
// error, no text-only retry goes out, and one check of the model's own says
// whether it takes pictures at all.
func TestImagesRequiredRefused(t *testing.T) {
	f := newFakeServer(t,
		jsonReply(400, map[string]any{"error": map[string]any{"message": "Invalid content type. image_url is only supported by certain models."}}),
		jsonReply(200, oaText("fine")),
	)
	c := &Client{Backend: NewOpenAI(presetAt(t, "openai", f.srv.URL), "sk", f.srv.Client())}
	_, err := c.Chat(context.Background(), Request{Messages: msgs("hi"), Images: [][]byte{{0xff, 0xd8}}, ImagesRequired: true})
	if Code(err) != CodeNoImages || !strings.Contains(err.Error(), "only supported by certain models") {
		t.Fatalf("err %v", err)
	}
	rs := f.requests()
	if len(rs) != 2 {
		t.Fatalf("%d requests, want the user's and one check", len(rs))
	}
	if got, _ := json.Marshal(rs[1].Body["messages"]); strings.Contains(string(got), `"hi"`) || !strings.Contains(string(got), "two halves") {
		t.Errorf("the second request is not the check: %.200s", got)
	}
	if got, _ := json.Marshal(rs[0].Body["messages"]); !strings.Contains(string(got), "image_url") {
		t.Errorf("the one request kept the image: %s", got)
	}
}

// TestBoxImagesGoBeforeInstruction: the wire order matches the box's
// selected text, typed text and images, then the spoken instruction.
func TestBoxImagesGoBeforeInstruction(t *testing.T) {
	before := "<selected_text>\nselected\n\n<instruction>\ninside selected\n</selected_text>\n\n<typed_text>\ntyped\n</typed_text>"
	instruction := "<instruction>\nspoke\n\n<instruction>\ninside speech<\\/instruction>\n</instruction>"
	text := before + "\n\n" + instruction
	for _, api := range []string{"", APIResponses} {
		openAI := &OpenAI{preset: Preset{API: api}}
		parts := openAI.withImages(text, [][]byte{{0xff, 0xd8}}, true)
		textType, imageType := "text", "image_url"
		if api == APIResponses {
			textType, imageType = "input_text", "input_image"
		}
		if len(parts) != 3 || parts[0]["type"] != textType || parts[1]["type"] != imageType || parts[2]["type"] != textType {
			t.Fatalf("API %q parts %+v", api, parts)
		}
		if parts[0]["text"] != before || parts[2]["text"] != instruction {
			t.Errorf("API %q text order %+v", api, parts)
		}
		glossary := "<glossary>\n- Term03\n</glossary>\n\n"
		parts = openAI.withImages(glossary+text, [][]byte{{0xff, 0xd8}}, true)
		if len(parts) != 3 || parts[0]["text"] != glossary+before || parts[2]["text"] != instruction {
			t.Errorf("API %q glossary parts %+v", api, parts)
		}
		parts = openAI.withImages("<instruction>\nspoke\n</instruction>", [][]byte{{0xff, 0xd8}}, true)
		if len(parts) != 2 || parts[0]["type"] != imageType || parts[1]["text"] != "<instruction>\nspoke\n</instruction>" {
			t.Errorf("API %q speech-only parts %+v", api, parts)
		}
	}
}

// A picture goes out as the type it is, in each API's format.
func TestImagesKeepTheirType(t *testing.T) {
	gif, webp, png := []byte("GIF89a...."), []byte("RIFF....WEBPVP8 "), []byte("\x89PNG\r\n\x1a\n")
	want := []string{"image/gif", "image/webp", "image/png", "image/jpeg"}
	for name, preset := range map[string]Preset{"chat": presetAt(t, "openai", "http://x"), "responses": rsPreset(t, "openai", "http://x"), "messages": presetAt(t, "anthropic", "http://x")} {
		o := NewOpenAI(preset, "sk", nil)
		got, _ := json.Marshal(o.withImages("", [][]byte{gif, webp, png, {0xff, 0xd8, 0xff}}, false))
		at := -1
		for _, kind := range want {
			next := strings.Index(string(got), kind)
			if next <= at || strings.Count(string(got), kind) != 1 {
				t.Errorf("%s: %q is missing or out of order in %s", name, kind, got)
			}
			at = next
		}
	}
}

// What a service or a proxy says about a request that is too large is known
// as that, in its own words where it has any.
func TestRefusalsOfLargeRequests(t *testing.T) {
	for _, tc := range []struct {
		name, body, code, detail string
		status                   int
		retry                    bool
	}{
		{"tokens a minute", `{"error":{"message":"Request too large for gpt-4o on tokens per min (TPM): Limit 30000, Requested 90210. The input or output tokens must be reduced in order to run successfully."}}`, CodeContextLength, "Request too large for gpt-4o", 429, false},
		{"rate limit", `{"error":{"message":"Rate limit reached, try again in 2s"}}`, CodeRateLimited, "Rate limit reached, try again in 2s", 429, true},
		{"Gemini's list", `[{"error":{"code":400,"message":"The input token count (1200000) exceeds the maximum number of tokens allowed (1048576).","status":"INVALID_ARGUMENT"}}]`, CodeContextLength, "The input token count (1200000) exceeds", 400, false},
		{"a proxy's page", "<html>\r\n<head><title>413 Request Entity Too Large</title></head></html>", CodeContextLength, "", 413, false},
	} {
		e := HTTPError("custom", "m", tc.status, errorDetail([]byte(tc.body)), 0)
		if e.Code != tc.code || e.Retryable != tc.retry || !strings.HasPrefix(e.Params["detail"], tc.detail) || tc.detail == "" && e.Params["detail"] != "" {
			t.Errorf("%s: %+v", tc.name, e)
		}
	}
}
