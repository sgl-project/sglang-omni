package harness

import (
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"sync/atomic"
	"testing"
	"time"
)

// Exercise the installed SDK's tool scheduler. The fake dsh can report a
// budget stop without catching a write dispatched before Go saw the usage.
func TestSignedHarnessDispatch(t *testing.T) {
	if os.Getenv("VOXTNEW_TEST_SIGNED_HARNESS") != "1" {
		t.Skip("opt in on a Mac with the pinned signed DeepSeek Harness")
	}
	bin, err := FindRuntime("/Applications")
	if err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct {
		name   string
		tokens int // zero omits usage
		deny   bool
		calls  int
	}{
		{"allow", 110, false, 2},
		{"deny", 110, true, 2},
		{"limit", 100000, false, 1},
		{"reserve", 52000, false, 1},
		{"unmetered", 0, false, 25},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Setenv("TMPDIR", "/tmp")
			home, err := filepath.EvalSymlinks(t.TempDir())
			if err != nil {
				t.Fatal(err)
			}
			t.Setenv("HOME", home)
			t.Setenv("TMPDIR", home)
			t.Setenv("PATH", "/usr/bin:/bin:/usr/sbin:/sbin")
			for _, proxy := range []string{"http_proxy", "https_proxy", "all_proxy", "no_proxy", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY"} {
				t.Setenv(proxy, "")
			}
			work, sdk := filepath.Join(home, "work"), filepath.Join(home, "sdk")
			for _, dir := range []string{work, sdk} {
				if err := os.Mkdir(dir, 0700); err != nil {
					t.Fatal(err)
				}
			}
			path := filepath.Join(work, "note.txt")
			if tc.deny {
				path = filepath.Join(home, "outside.txt")
			}
			if err := os.WriteFile(path, []byte("original"), 0600); err != nil {
				t.Fatal(err)
			}
			var calls atomic.Int32
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				n := int(calls.Add(1))
				if n > tc.calls || r.URL.Path != "/v1/chat/completions" || r.Header.Get("Authorization") != "Bearer fixture" {
					t.Errorf("unexpected model request %d", n)
					http.Error(w, "stop", http.StatusBadRequest)
					return
				}
				tool := "write"
				args := map[string]string{"file_path": path, "content": "updated"}
				switch {
				case tc.tokens == 0 && n < tc.calls:
					tool, args = "read", map[string]string{"file_path": path}
				case tc.tokens > 0 && n == 2:
					tool = ""
				case tc.deny:
					args["sandbox_permissions"] = "danger-full-access"
					args["justification"] = "Update one test document."
				}
				streamDispatchFixture(w, n, tool, args, tc.tokens)
			}))
			defer server.Close()
			s := New(Config{
				Dir: work, Home: sdk, Approve: true, Bare: true,
				Command: []string{bin}, Verify: VerifyDesktop,
				BaseURL: server.URL + "/v1", Model: "local-fixture", Env: []string{CompatibleKeyEnv + "=fixture"},
			})
			defer s.Close()
			say(t, s, "Update the test document.")
			// The signed app takes longer to start on a busy build host
			// than the fake runtime used by until.
			deadline := time.NewTimer(75 * time.Second)
			defer deadline.Stop()
			wait := func() Snapshot {
				t.Helper()
				for {
					now := s.Snapshot()
					if now.State == Asking || rested(now) {
						return now
					}
					select {
					case <-s.Changes():
					case <-deadline.C:
						t.Fatalf("dispatch timeout after %d requests", calls.Load())
					}
				}
			}
			now := wait()
			if tc.deny {
				if len(now.Asks) != 1 || now.Asks[0].Step.Tool != "write" || !now.Asks[0].Matched {
					t.Fatal("missing write approval")
				}
				ask := now.Asks[0]
				if target, err := approvalPath(ask.Step); err != nil || target != path {
					t.Fatal("unexpected approval target")
				}
				if err := s.Allow(ask.ID, false); err != nil {
					t.Fatal(err)
				}
				now = wait()
				if len(now.Steps) != 1 || !now.Steps[0].Denied {
					t.Fatal("missing denial")
				}
			}
			s.Close()
			if tc.calls == 2 {
				if now.State != Waiting || now.Result != "done" {
					t.Fatalf("unexpected result %s/%s", now.State, now.Reason)
				}
			} else if now.State != Stopped || now.Reason != ReasonBudget || now.TurnTokens != tc.tokens {
				t.Fatalf("expected budget stop, got %s/%s with %d tokens", now.State, now.Reason, now.TurnTokens)
			}
			if got := int(calls.Load()); got != tc.calls {
				t.Errorf("got %d requests, want %d", got, tc.calls)
			}
			want := "original"
			if tc.name == "allow" {
				want = "updated"
			}
			if b, err := os.ReadFile(path); err != nil || string(b) != want {
				t.Errorf("expected %q after dispatch, got %q (%v)", want, b, err)
			}
		})
	}
}

// Return one deterministic OpenAI-compatible streaming response. Keep tool
// IDs unique so repeated steps cannot look like replayed SDK events.
func streamDispatchFixture(w http.ResponseWriter, n int, tool string, args map[string]string, tokens int) {
	type object = map[string]any
	delta := object{"role": "assistant"}
	finish := "stop"
	if tool == "" {
		delta["content"] = "done"
	} else {
		finish = "tool_calls"
		data, _ := json.Marshal(args) // string keys and values only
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
