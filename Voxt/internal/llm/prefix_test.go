package llm

import (
	"context"
	"net/http"
	"testing"
)

func prefixReply() map[string]any {
	return map[string]any{
		"model": "m", "choices": []any{map[string]any{"message": map[string]any{"content": ""}, "finish_reason": "length"}},
		"usage": map[string]any{"prompt_tokens": 400, "completion_tokens": 0, "total_tokens": 400,
			"prompt_tokens_details": map[string]any{"cached_tokens": 300}},
	}
}

// Zero output must survive user output limits and expert JSON overrides;
// the next ordinary Chat must still use its normal generation settings.
func TestPrefixPrefillZeroOutputAndAccounting(t *testing.T) {
	server := newFakeServer(t, jsonReply(200, prefixReply()), jsonReply(200, oaText("Ready.")))
	preset := presetAt(t, "sglang", server.srv.URL)
	preset.DefaultModel = "m"
	preset.Generation = Generation{MaxOutputTokens: ptr(500), ExtraBody: map[string]any{
		"max_tokens": 900, "max_completion_tokens": 800, "stream": true, "n": 4,
	}}
	client := &Client{Backend: NewOpenAI(preset, "test-key", server.srv.Client()), Meter: &Meter{}}
	request := Request{Messages: msgs("the growing prefix"), OnDelta: func(string) { t.Error("prefill streamed text") }}
	response, err := client.PrefillPrefix(context.Background(), request)
	if err != nil || response.Text != "" || response.Usage.CompletionTokens != 0 || response.Usage.CachedTokens != 300 || client.Meter.Total() != response.Usage {
		t.Fatalf("prefill=%+v meter=%+v error=%v", response, client.Meter.Total(), err)
	}
	got := server.requests()[0]
	if got.Path != "/v1/chat/completions" || got.Header.Get("Authorization") != "Bearer test-key" ||
		got.Body["max_tokens"] != 0.0 || got.Body["max_completion_tokens"] != 0.0 || got.Body["stream"] != false || got.Body["n"] != 1.0 {
		t.Fatalf("zero-output contract lost: %+v", got)
	}
	response, err = client.Chat(context.Background(), Request{Messages: request.Messages})
	if err != nil || response.Text != "Ready." || server.requests()[1].Body["max_tokens"] != 900.0 || client.Meter.Total().TotalTokens != 418 {
		t.Fatalf("ordinary generation changed: response=%+v error=%v", response, err)
	}
}

func TestPrefixPrefillRejectsUnsupportedProvidersWithoutSending(t *testing.T) {
	for _, api := range []string{"", APIResponses, APIMessages} {
		server := newFakeServer(t, jsonReply(200, prefixReply()))
		preset := presetAt(t, "deepseek", server.srv.URL)
		preset.API = api
		client := &Client{Backend: NewOpenAI(preset, "test-key", server.srv.Client())}
		if client.CanPrefillPrefix() || client.CleanupMode() != CleanupSpeculative {
			t.Fatalf("DeepSeek API %q advertised unsupported zero-output prefill", api)
		}
		_, err := client.PrefillPrefix(context.Background(), Request{Messages: msgs("text")})
		if Code(err) != CodeConfig || len(server.requests()) != 0 {
			t.Fatalf("unsupported prefill: error=%v requests=%d", err, len(server.requests()))
		}
	}
}

func TestPrefixPrefillNeverRetriesOrAdoptsOutput(t *testing.T) {
	for name, reply := range map[string]http.HandlerFunc{
		"rejected":  jsonReply(400, map[string]any{"error": map[string]any{"message": "max_tokens must be at least 1"}}),
		"busy":      jsonReply(503, map[string]any{"error": map[string]any{"message": "busy"}}),
		"generated": jsonReply(200, oaText("not a prefill")),
	} {
		t.Run(name, func(t *testing.T) {
			server := newFakeServer(t, reply)
			preset := presetAt(t, "sglang", server.srv.URL)
			preset.DefaultModel = "m"
			client := &Client{Backend: NewOpenAI(preset, "test-key", server.srv.Client()), Meter: &Meter{}, Retry: RetryPolicy{MaxAttempts: 3}}
			response, err := client.PrefillPrefix(context.Background(), Request{Messages: msgs("text")})
			if err == nil || response.Text != "" || len(server.requests()) != 1 || len(client.Meter.Snapshot()) != 1 {
				t.Fatalf("response=%+v error=%v requests=%d", response, err, len(server.requests()))
			}
			if name == "generated" && (Code(err) != CodeBadResponse || client.Meter.Total().CompletionTokens != 7) {
				t.Fatalf("unexpected generation was hidden from accounting: response=%+v error=%v", response, err)
			}
		})
	}
}
