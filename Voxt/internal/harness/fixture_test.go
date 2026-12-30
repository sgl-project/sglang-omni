package harness

import (
	"encoding/json"
	"fmt"
	"net/http"
	"testing"
	"time"
)

// Return one deterministic OpenAI-compatible streaming response. Keep tool
// IDs unique so repeated steps cannot look like replayed SDK events.
func streamDispatchFixture(w http.ResponseWriter, n int, tool string, args any, tokens int) {
	type object = map[string]any
	delta := object{"role": "assistant"}
	finish := "stop"
	if tool == "" {
		delta["content"] = "done"
	} else {
		finish = "tool_calls"
		data, _ := json.Marshal(args) // fixed fixture maps only
		delta["tool_calls"] = []object{{"index": 0, "id": fmt.Sprintf("call-%d", n), "type": "function", "function": object{"name": tool, "arguments": string(data)}}}
	}
	w.Header().Set("Content-Type", "text/event-stream")
	chunk := func(data object) {
		data["id"] = fmt.Sprintf("reply-%d", n)
		data["object"] = "chat.completion.chunk"
		data["model"] = "local-fixture"
		data["created"] = time.Now().Unix()
		body, _ := json.Marshal(data) // fixed fixture types only
		fmt.Fprintf(w, "data: %s\n\n", body)
	}
	chunk(object{"choices": []object{{"index": 0, "delta": delta, "finish_reason": nil}}})
	chunk(object{"choices": []object{{"index": 0, "delta": object{}, "finish_reason": finish}}})
	if tokens > 0 {
		chunk(object{"choices": []object{}, "usage": object{"prompt_tokens": tokens - 10, "completion_tokens": 10, "total_tokens": tokens}})
	}
	fmt.Fprint(w, "data: [DONE]\n\n")
}

// jsonText is s quoted for JSON, such as a Windows path.
func jsonText(s string) string {
	data, _ := json.Marshal(s)
	return string(data)
}

// setHome makes dir the user's home folder for the test, as
// os.UserHomeDir finds it: HOME, or USERPROFILE on Windows.
func setHome(t *testing.T, dir string) {
	t.Helper()
	t.Setenv("HOME", dir)
	t.Setenv("USERPROFILE", dir)
}
