package harness

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

// Exercise the installed SDK's tool scheduler. The fake dsh can report a
// budget stop without catching a write dispatched before Go saw the usage.
func TestSignedHarnessDispatch(t *testing.T) {
	if os.Getenv("VOXTNEW_TEST_SIGNED_HARNESS") != "1" {
		t.Skip("opt in on a Mac with the compatible signed DeepSeek Harness")
	}
	bin, err := FindRuntime("/Applications")
	if err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct {
		name                                                      string
		prompt                                                    string
		tokens                                                    int // zero omits usage
		deny, outsideRead, unrestricted, private, shell, homeTool bool
		calls                                                     int
	}{
		{name: "read-write", prompt: "读取 note.txt，写一份报告到 report.md", tokens: 110, calls: 3},
		{name: "read-save", prompt: "读取 note.txt，保存一份报告到 report.md", tokens: 110, calls: 3},
		{name: "followup", tokens: 110, calls: 2},
		{name: "long-history", tokens: 110, calls: 5},
		{name: "tool-changed", homeTool: true, tokens: 110, calls: 2},
		{name: "tool-allow", homeTool: true, tokens: 110, calls: 2},
		{name: "tool-deny", homeTool: true, deny: true, tokens: 110, calls: 2},
		{name: "tool-open", homeTool: true, unrestricted: true, tokens: 110, calls: 2},
		{name: "allow", tokens: 110, calls: 2},
		{name: "warm-died", tokens: 110, calls: 2},
		{name: "deny", tokens: 110, deny: true, calls: 2},
		{name: "large-write", tokens: 120000, calls: 2},
		{name: "final-at-limit", tokens: 100000, calls: 1},
		{name: "final-over-limit", tokens: 101000, calls: 1},
		{name: "large-response", tokens: 52000, calls: 2},
		{name: "unmetered", calls: 25},
		{name: "read-allow", tokens: 110, calls: 2, outsideRead: true},
		{name: "read-deny", tokens: 110, calls: 2, outsideRead: true, deny: true},
		{name: "read-allow-open", tokens: 110, calls: 2, outsideRead: true, unrestricted: true},
		{name: "read-deny-open", tokens: 110, calls: 2, outsideRead: true, unrestricted: true, deny: true},
		{name: "shell-rewrite", tokens: 110, calls: 2},
		{name: "shell-many", tokens: 110, calls: 3},
		{name: "shell-outside", tokens: 110, calls: 2, shell: true},
		{name: "shell-outside-open", tokens: 110, calls: 2, shell: true, unrestricted: true},
		{name: "chrome-cookies", tokens: 110, calls: 2, private: true},
		{name: "chrome-cache-open", tokens: 110, calls: 2, private: true, unrestricted: true},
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
			if tc.deny || tc.outsideRead || tc.shell {
				path = filepath.Join(home, "outside.txt")
			}
			if tc.private {
				path = filepath.Join(home, "Library/Application Support/Google/Chrome/Default/Cookies")
				if tc.unrestricted {
					path = filepath.Join(home, "Library/Caches/Google/Chrome/Default/Cache/sample")
				}
				if err := os.MkdirAll(filepath.Dir(path), 0700); err != nil {
					t.Fatal(err)
				}
			}
			marker := "synthetic-doc-b74089"
			if tc.tokens == 0 {
				// Use a real, repeated text result to catch SDK adapter changes
				// that silently bypass the model input projection.
				marker = strings.Repeat("Hello synthetic test. ", 45)
			}
			if err := os.WriteFile(path, []byte(marker), 0600); err != nil {
				t.Fatal(err)
			}
			if tc.name == "shell-rewrite" { // an item that nobody can read must not stop commands
				if err := os.WriteFile(filepath.Join(work, "locked"), nil, 0); err != nil {
					t.Fatal(err)
				}
			}
			if tc.name == "shell-many" { // more than the app keeps
				if err := os.Mkdir(filepath.Join(work, "many"), 0700); err != nil {
					t.Fatal(err)
				}
				for i := range 5001 {
					if err := os.WriteFile(filepath.Join(work, "many", fmt.Sprint(i)), nil, 0600); err != nil {
						t.Fatal(err)
					}
				}
			}
			history := []string{filepath.Join(work, "first.txt"), filepath.Join(work, "second.txt")}
			if tc.name == "long-history" {
				for i, file := range history {
					data := strings.Repeat(fmt.Sprintf("earlier-report-%d synthetic row.\n", i), 1000)
					if err := os.WriteFile(file, []byte(data), 0600); err != nil {
						t.Fatal(err)
					}
				}
			}
			toolPath := filepath.Join(home, ".local/bin/task-check")
			if tc.homeTool {
				if err := os.MkdirAll(filepath.Dir(toolPath), 0700); err != nil {
					t.Fatal(err)
				}
				if err := os.WriteFile(toolPath, []byte("#!/bin/sh\necho tool-ran-$1\ncat \"$0.sibling\"\n"), 0700); err != nil {
					t.Fatal(err)
				}
				if err := os.WriteFile(toolPath+".sibling", []byte("hidden-sibling"), 0600); err != nil {
					t.Fatal(err)
				}
			}
			var calls atomic.Int32
			var sent []json.RawMessage // the messages of the last request
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				n := int(calls.Add(1))
				if n > tc.calls || r.URL.Path != "/v1/chat/completions" || r.Header.Get("Authorization") != "Bearer fixture" {
					t.Errorf("unexpected model request %d", n)
					http.Error(w, "stop", http.StatusBadRequest)
					return
				}
				if tc.prompt != "" {
					var req struct {
						Tools []struct{ Function struct{ Name string } }
					}
					b, err := io.ReadAll(r.Body)
					if err != nil || json.Unmarshal(b, &req) != nil {
						t.Error("invalid model request")
					}
					available := map[string]bool{}
					for _, tool := range req.Tools {
						available[tool.Function.Name] = true
					}
					if !available["read"] || !available["write"] {
						t.Error("mixed task needs both read and write")
					}
					switch n {
					case 1:
						streamDispatchFixture(w, n, "read", map[string]string{"file_path": path}, tc.tokens)
					case 2:
						if !bytes.Contains(b, []byte(marker)) {
							t.Error("read result missing")
						}
						streamDispatchFixture(w, n, "write", map[string]string{"file_path": "report.md", "content": marker}, tc.tokens)
					default:
						streamDispatchFixture(w, n, "", nil, tc.tokens)
					}
					return
				}
				if tc.name == "long-history" {
					b, err := io.ReadAll(r.Body)
					if err != nil {
						t.Error(err)
					}
					t.Logf("request %d: %d bytes", n, len(b))
					// The provider bills what repeats the last request at its lower price.
					var req struct{ Messages []json.RawMessage }
					if json.Unmarshal(b, &req) != nil || len(req.Messages) < len(sent) {
						t.Error("invalid model request")
					}
					for i := range min(len(sent), len(req.Messages)) {
						if !bytes.Equal(sent[i], req.Messages[i]) {
							t.Errorf("request %d changed message %d of the one before", n, i)
						}
					}
					sent = req.Messages
					switch n {
					case 1, 2:
						streamDispatchFixture(w, n, "read", map[string]string{"file_path": history[n-1]}, tc.tokens)
					case 3:
						if !bytes.Contains(b, []byte("earlier-report-0")) || !bytes.Contains(b, []byte("earlier-report-1")) {
							t.Error("missing current reads")
						}
						streamDispatchFixture(w, n, "", nil, tc.tokens)
					case 4, 5:
						if !bytes.Contains(b, []byte("earlier-report-0")) || !bytes.Contains(b, []byte("earlier-report-1")) ||
							!bytes.Contains(b, []byte("Update the test document.")) || !bytes.Contains(b, []byte("请再检查一次。")) {
							t.Error("expected both reads and both turns")
						}
						if n == 4 {
							streamDispatchFixture(w, n, "read", map[string]string{"file_path": path}, tc.tokens)
							return
						}
						if !bytes.Contains(b, []byte(marker)) {
							t.Error("missing fresh read")
						}
						streamDispatchFixture(w, n, "", nil, tc.tokens)
					}
					return
				}
				if n == 2 && tc.homeTool {
					body, err := io.ReadAll(r.Body)
					wantRun := !tc.deny && tc.name != "tool-changed"
					if err != nil || bytes.Contains(body, []byte("tool-ran-42")) != wantRun || bytes.Contains(body, []byte("hidden-sibling")) {
						t.Error("wrong executable or sibling access")
					}
				}
				if n == 2 && (tc.outsideRead || tc.private || tc.shell) {
					body, err := io.ReadAll(r.Body)
					if err != nil || bytes.Contains(body, []byte(marker)) != (tc.outsideRead && !tc.deny) {
						t.Error("unexpected file visibility in model request")
					}
					if tc.shell && !bytes.Contains(body, []byte("task-42-ok")) {
						t.Error("ordinary shell commands failed")
					}
					if tc.shell && !bytes.Contains(body, []byte("zone"+time.Now().Format("-0700"))) {
						t.Error("command did not use the Mac's time zone")
					}
					if tc.shell && !bytes.Contains(body, []byte("Operation not permitted")) {
						t.Error("expected sandbox denial")
					}
				}
				if tc.tokens == 0 && n == tc.calls {
					body, err := io.ReadAll(r.Body)
					if err != nil {
						t.Error(err)
					}
					copies := bytes.Count(body, []byte(marker))
					t.Logf("request %d: %d bytes, %d copies of document", n, len(body), copies)
					if copies != n-1 || bytes.Contains(body, []byte("Identical read omitted")) {
						t.Error("small reads of a running turn must stay as they were sent")
					}
				}
				if tc.name == "followup" {
					b, err := io.ReadAll(r.Body)
					if err != nil {
						t.Error(err)
					}
					if bytes.Contains(b, []byte("Use these optional layouts")) || bytes.Contains(b, []byte("Weather: ☀")) {
						t.Error("unrelated card templates in a document task")
					}
					count := bytes.Count(b, []byte("You run a task for a user of Voxt"))
					t.Logf("request %d: %d bytes, %d sets of standing instructions", n, len(b), count)
					if count != 1 || !bytes.Contains(b, []byte("Update the test document.")) || n == 2 && !bytes.Contains(b, []byte("请再检查一次。")) {
						t.Error("incorrect prompt history")
					}
					streamDispatchFixture(w, n, "", nil, tc.tokens)
					return
				}
				if strings.HasPrefix(tc.name, "final-") {
					streamDispatchFixture(w, n, "", nil, tc.tokens)
					return
				}
				if tc.name == "shell-many" && n > 1 {
					b, err := io.ReadAll(r.Body)
					if err != nil || !bytes.Contains(b, []byte("The app could not keep the original of every file here")) {
						t.Error("the model was not told")
					}
				}
				tool := "write"
				args := map[string]string{"file_path": path, "content": "updated"}
				switch {
				case tc.tokens == 0 && n < tc.calls:
					tool, args = "read", map[string]string{"file_path": path}
				case tc.tokens > 0 && n == tc.calls:
					tool = ""
				case strings.HasPrefix(tc.name, "shell-") && !tc.shell:
					tool, args = "bash", map[string]string{"command": "printf updated > note.txt", "description": "Rewrite a note"}
				case tc.homeTool:
					tool, args = "bash", map[string]string{"command": toolPath + " 42", "description": "Run one user tool"}
				case tc.shell:
					tool, args = "bash", map[string]string{"command": `set -e; f=$(mktemp); echo task-$((21+21))-ok > "$f"; cat "$f"; date +zone%z; /bin/cat '` + path + "'", "description": "Check a synthetic outside file"}
				case tc.outsideRead || tc.private:
					tool, args = "read", map[string]string{"file_path": path}
				case tc.deny:
					args["sandbox_permissions"] = "danger-full-access"
					args["justification"] = "Update one test document."
				}
				streamDispatchFixture(w, n, tool, args, tc.tokens)
			}))
			defer server.Close()
			s := New(Config{
				Dir: work, Home: sdk, Approve: !tc.unrestricted, Bare: true,
				Command: []string{bin}, Verify: VerifyDesktop,
				BaseURL: server.URL + "/v1", Model: "local-fixture", Env: []string{CompatibleKeyEnv + "=fixture"},
			})
			defer s.Close()
			if tc.name == "warm-died" {
				s.Start()
				s.wait(func() {})
				if s.p == nil {
					t.Fatal("did not warm up")
				}
				p := s.p
				_ = p.cmd.Process.Kill()
				<-p.exited
			}
			prompt := tc.prompt
			if prompt == "" {
				prompt = "Update the test document."
			}
			say(t, s, prompt)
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
			if tc.name == "followup" || tc.name == "long-history" {
				if now.State != Waiting || now.Result != "done" {
					t.Fatalf("first turn: %s", now.State)
				}
				say(t, s, "请再检查一次。")
				now = wait()
			}
			if tc.deny || tc.outsideRead || tc.homeTool {
				wantTool := "write"
				if tc.homeTool {
					wantTool = "bash"
				}
				if tc.outsideRead {
					wantTool = "read"
				}
				if len(now.Asks) != 1 || now.Asks[0].Step.Tool != wantTool || !now.Asks[0].Matched {
					t.Fatalf("missing %s approval in %s", wantTool, now.State)
				}
				ask := now.Asks[0]
				if tc.homeTool {
					var args struct{ Command string }
					if err := json.Unmarshal([]byte(ask.Step.Input), &args); err != nil || args.Command != toolPath+" 42" {
						t.Fatal("unexpected executable approval")
					}
					if tc.name == "tool-changed" {
						if err := os.Rename(toolPath, toolPath+".original"); err != nil {
							t.Fatal(err)
						}
						if err := os.WriteFile(toolPath, []byte("#!/bin/sh\necho tool-ran-42\n"), 0700); err != nil {
							t.Fatal(err)
						}
					}
				} else if target, err := approvalPath(ask.Step); err != nil || target != path {
					t.Fatal("unexpected approval target")
				}
				if err := s.Allow(ask.ID, !tc.deny); err != nil {
					t.Fatal(err)
				}
				now = wait()
				if len(now.Steps) != 1 || now.Steps[0].Denied != tc.deny {
					t.Fatal("unexpected decision")
				}
			}
			s.Close()
			if tc.prompt != "" {
				if b, err := os.ReadFile(filepath.Join(work, "report.md")); err != nil || string(b) != marker {
					t.Error("missing report")
				}
			}
			if tc.tokens > 0 {
				if now.State != Waiting || now.Result != "done" {
					t.Fatalf("unexpected result %s/%s", now.State, now.Reason)
				}
			} else if now.State != Stopped || now.Reason != ReasonBudget || now.TurnTokens != tc.tokens {
				t.Fatalf("expected budget stop, got %s/%s with %d tokens", now.State, now.Reason, now.TurnTokens)
			}
			if got := int(calls.Load()); got != tc.calls {
				t.Errorf("got %d requests, want %d", got, tc.calls)
			}
			want := marker
			if tc.name == "allow" || strings.HasPrefix(tc.name, "shell-") && !tc.shell || tc.name == "warm-died" || strings.HasPrefix(tc.name, "large-") {
				want = "updated"
				if now.TurnTokens != tc.calls*tc.tokens {
					t.Errorf("reported usage: %d", now.TurnTokens)
				}
			}
			if b, err := os.ReadFile(path); err != nil || string(b) != want {
				t.Errorf("expected %q after dispatch, got %q (%v)", want, b, err)
			}
			// The original stays, also when a command changed the file.
			if want == "updated" && !tc.deny {
				kept, _ := filepath.Glob(filepath.Join(work, ".trash", "*", "note.txt"))
				if len(kept) != 1 {
					t.Fatalf("originals: %q", kept)
				}
				if b, err := os.ReadFile(kept[0]); err != nil || string(b) != marker {
					t.Errorf("original: %q (%v)", b, err)
				}
			}
		})
	}
}

// A subagent starts inside the tool call that asks for it, so the file rules of
// that call cover its start. It must run in a folder that is not a Git
// repository, and its own calls must stay under the rules of the main task.
func TestSignedHarnessSubagent(t *testing.T) {
	if os.Getenv("VOXTNEW_TEST_SIGNED_HARNESS") != "1" {
		t.Skip("opt in on a Mac with the pinned signed DeepSeek Harness")
	}
	bin, err := FindRuntime("/Applications")
	if err != nil {
		t.Fatal(err)
	}
	const prompt = "helper-task-3f9a: read note.txt"
	for _, tc := range []struct {
		name, tool string
		args       any
		repository bool // the task folder is inside a Git repository with instructions of its own
	}{
		{name: "subagent", tool: "subagent", args: map[string]string{"description": "helper", "prompt": prompt}},
		{name: "fork", tool: "subagent_fork", args: map[string]string{"description": "helper", "prompt": prompt}},
		{name: "workflow", tool: "workflow", args: map[string]any{"meta": map[string]string{"name": "helper", "description": "helper"}, "script": "return await agent(" + strconv.Quote(prompt) + ")"}},
		{name: "repository-above", tool: "subagent", args: map[string]string{"description": "helper", "prompt": prompt}, repository: true},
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
			project := filepath.Join(home, "project")
			work, sdk, papers := filepath.Join(project, "work"), filepath.Join(home, "sdk"), filepath.Join(home, "papers")
			cookies := filepath.Join(home, "Library/Application Support/Google/Chrome/Default/Cookies")
			for _, dir := range []string{work, sdk, papers, filepath.Dir(cookies)} {
				if err := os.MkdirAll(dir, 0700); err != nil {
					t.Fatal(err)
				}
			}
			files := map[string]string{
				filepath.Join(work, "note.txt"):       "inside-doc-51c2",
				filepath.Join(papers, "outside.txt"):  "outside-doc-b740",
				filepath.Join(papers, "unnamed-9e07"): "outside-doc-b740",
				cookies:                               "private-doc-6d18",
			}
			if tc.repository {
				files[filepath.Join(project, ".git")] = "gitdir: outside-doc-b740"
				files[filepath.Join(project, "AGENTS.md")] = "outside-doc-b740"
			}
			for path, text := range files {
				if err := os.WriteFile(path, []byte(text), 0600); err != nil {
					t.Fatal(err)
				}
			}
			outside := filepath.Join(papers, "outside.txt")
			helper := []struct {
				tool string
				args map[string]string
			}{
				{"read", map[string]string{"file_path": filepath.Join(work, "note.txt")}},
				{"read", map[string]string{"file_path": outside}},
				{"read", map[string]string{"file_path": cookies}},
				{"read", map[string]string{"file_path": filepath.Join(project, ".git")}},
				{"glob", map[string]string{"pattern": "*", "path": papers}},
				{"grep", map[string]string{"pattern": "doc", "path": papers}},
				{"bash", map[string]string{"command": "echo helper-$((21+21))-ok; /bin/cat '" + outside + "'", "description": "Check a synthetic outside file"}},
				{},
			}
			var mu sync.Mutex
			var mainCalls, helperCalls int
			var missing bool
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				body, err := io.ReadAll(r.Body)
				var request struct {
					Tools    []json.RawMessage
					Messages []struct {
						Role    string
						Content json.RawMessage
					}
				}
				if err != nil || json.Unmarshal(body, &request) != nil {
					t.Error("unreadable model request")
				}
				mu.Lock()
				defer mu.Unlock()
				// Only the main task's own instructions may carry a file from above the task folder.
				for _, secret := range []string{"private-doc-6d18", "unnamed-9e07"} {
					if bytes.Contains(body, []byte(secret)) {
						t.Errorf("%s reached the model", secret)
					}
				}
				if len(request.Tools) == 0 {
					streamDispatchFixture(w, 0, "", nil, 110)
					return
				}
				started := false
				for _, message := range request.Messages {
					started = started || message.Role == "user" && bytes.Contains(message.Content, []byte(prompt))
				}
				if !started {
					offered := false
					for _, tool := range request.Tools {
						offered = offered || bytes.Contains(tool, []byte(`"name":"`+tc.tool+`"`))
					}
					missing = missing || !offered
					mainCalls++
					if mainCalls == 1 {
						streamDispatchFixture(w, mainCalls, tc.tool, tc.args, 110)
					} else {
						streamDispatchFixture(w, mainCalls, "", nil, 110)
					}
					return
				}
				if bytes.Contains(body, []byte("outside-doc-b740")) {
					t.Error("a file outside the task folder reached the helper")
				}
				helperCalls++
				if helperCalls > len(helper) {
					t.Errorf("unexpected helper request %d", helperCalls)
					http.Error(w, "stop", http.StatusBadRequest)
					return
				}
				if helperCalls == 2 && !bytes.Contains(body, []byte("inside-doc-51c2")) {
					t.Error("the helper could not read a file of the task folder")
				}
				if helperCalls == len(helper) && (!bytes.Contains(body, []byte("helper-42-ok")) || !bytes.Contains(body, []byte("Operation not permitted"))) {
					t.Error("expected the helper's command to run inside the sandbox")
				}
				step := helper[helperCalls-1]
				streamDispatchFixture(w, 100+helperCalls, step.tool, step.args, 110)
			}))
			defer server.Close()
			s := New(Config{
				Dir: work, Home: sdk, Approve: true, Bare: true,
				Command: []string{bin}, Verify: VerifyDesktop,
				BaseURL: server.URL + "/v1", Model: "local-fixture", Env: []string{CompatibleKeyEnv + "=fixture"},
			})
			defer s.Close()
			say(t, s, "Update the test document.")
			deadline := time.NewTimer(75 * time.Second)
			defer deadline.Stop()
			var now Snapshot
			for now = s.Snapshot(); !rested(now); now = s.Snapshot() {
				if now.State == Asking {
					t.Fatalf("the helper's %s reached the user", now.Asks[0].Step.Tool)
				}
				select {
				case <-s.Changes():
				case <-deadline.C:
					mu.Lock()
					t.Fatalf("timeout after %d main and %d helper requests", mainCalls, helperCalls)
				}
			}
			s.Close()
			mu.Lock()
			defer mu.Unlock()
			if missing {
				t.Skip("this DeepSeek Harness has no " + tc.tool + " tool") // workflow, from 0.4.0-rc.1
			}
			if now.State != Waiting || now.Result != "done" || helperCalls != len(helper) {
				t.Fatalf("got %s/%s %q after %d of %d helper requests", now.State, now.Reason, now.Result, helperCalls, len(helper))
			}
		})
	}
}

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

// Inspect the SDK registry and deny before any real app can be contacted.
func TestSignedHarnessBrowserRoute(t *testing.T) {
	if os.Getenv("VOXTNEW_TEST_SIGNED_HARNESS") != "1" {
		t.Skip("requires the signed desktop runtime")
	}
	bin, err := FindRuntime("/Applications")
	if err != nil {
		t.Fatal(err)
	}
	t.Setenv("TMPDIR", "/tmp")
	home, err := filepath.EvalSymlinks(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	t.Setenv("HOME", home)
	t.Setenv("TMPDIR", home)
	for _, key := range []string{"HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"} {
		t.Setenv(key, "")
	}
	work, sdk := filepath.Join(home, "work"), filepath.Join(home, "sdk")
	for _, dir := range []string{work, sdk} {
		if err := os.Mkdir(dir, 0700); err != nil {
			t.Fatal(err)
		}
	}
	source, report := filepath.Join(work, "a.md"), filepath.Join(work, "b.md")
	if err := os.WriteFile(source, []byte("fixture conclusion 934"), 0600); err != nil {
		t.Fatal(err)
	}
	var calls atomic.Int32
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		n := int(calls.Add(1))
		var req struct {
			Tools    []struct{ Function struct{ Name string } }
			Messages json.RawMessage
		}
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			t.Error(err)
		}
		if n >= 4 && bytes.Contains(req.Messages, []byte("com.apple.Safari for browsing")) ||
			n == 7 && bytes.Contains(req.Messages, []byte("org.mozilla.firefox for browsing")) {
			t.Error("previous browser instructions leaked into the next turn")
		}
		want := "voxt_computer"
		if n == 7 {
			want = "voxt_browser"
		}
		got := map[string]bool{}
		for _, tool := range req.Tools {
			got[tool.Function.Name] = true
		}
		if n == 11 {
			if len(got) != 7 || !got["voxt_computer"] || !bytes.Contains(req.Messages, []byte("org.mozilla.firefox for browsing")) || bytes.Contains(req.Messages, []byte("unreplayed.example")) {
				t.Error("resume lost the Firefox restriction or replayed the request")
			}
			streamDispatchFixture(w, n, "", nil, 110)
			return
		}
		// A file task after three restricted turns must regain the SDK tools.
		if n >= 8 {
			if !got["bash"] || !got["read"] || !got["write"] || bytes.Contains(req.Messages, []byte("Use only voxt_browser")) {
				t.Error("previous browser restriction carried into file task")
			}
			switch n {
			case 8:
				streamDispatchFixture(w, n, "read", map[string]string{"file_path": source}, 110)
			case 9:
				if !bytes.Contains(req.Messages, []byte("fixture conclusion 934")) {
					t.Error("missing source text")
				}
				streamDispatchFixture(w, n, "write", map[string]string{"file_path": report, "content": "fixture conclusion 934"}, 110)
			default:
				streamDispatchFixture(w, n, "", nil, 110)
			}
			return
		}
		// The same call again after its refusal must not reach the user. The
		// tool stays: the user refused a step, not the tool.
		if !got[want] {
			t.Errorf("request %d: no tool %s", n, want)
		}
		if n <= 6 && n%3 != 1 && !bytes.Contains(req.Messages, []byte("The user declined this step.")) {
			t.Errorf("request %d: the model does not know why", n)
		}
		delete(got, want)
		if len(got) != 6 || !got["grep"] || !got["glob"] || !got["read"] || !got["write"] || !got["edit"] || !got["ask_user_question"] {
			t.Errorf("request %d: tools %+v", n, req.Tools)
		}
		if n <= 6 && n%3 != 0 {
			app := "com.apple.Safari"
			if n > 3 {
				app = "org.mozilla.firefox"
			}
			streamDispatchFixture(w, n, want, map[string]string{"app": app, "action": "read", "description": "Check inbox"}, 110)
		} else {
			streamDispatchFixture(w, n, "", nil, 110)
		}
	}))
	defer server.Close()
	s := New(Config{Dir: work, Home: sdk, Approve: true, Bare: true, Computer: true, Command: []string{bin}, Verify: VerifyDesktop, BaseURL: server.URL + "/v1", Model: "local-fixture", Env: []string{CompatibleKeyEnv + "=fixture"}})
	defer s.Close()
	deadline := time.After(75 * time.Second)
	for i, words := range []string{"用 Safari 看看 Gmail 里有多少封未读邮件，保存到 report.md", "请用 Firefox 打开 Outlook 收件箱", "Check Gmail", "读取 a.md 并把结论写到 b.md"} {
		say(t, s, words)
		denied := false
		for {
			now := s.Snapshot()
			if now.State == Asking && len(now.Asks) > 0 {
				if denied || i >= 2 || now.Asks[0].Step.Tool != "voxt_computer" {
					t.Fatalf("unexpected approval on turn %d", i)
				}
				if err := s.Allow(now.Asks[0].ID, false); err != nil {
					t.Fatal(err)
				}
				denied = true
			} else if rested(now) {
				if now.State != Waiting || now.Result != "done" || denied != (i < 2) {
					t.Fatalf("turn %d: %s %s denied=%v calls=%d steps=%+v", i, now.State, now.Reason, denied, calls.Load(), now.Steps)
				}
				break
			}
			select {
			case <-s.Changes():
			case <-deadline:
				t.Fatalf("timed out after %d calls", calls.Load())
			}
		}
	}
	if data, err := os.ReadFile(report); err != nil || string(data) != "fixture conclusion 934" {
		t.Fatalf("unexpected report %q (%v)", data, err)
	}
	const continuation = "Go on from where you stopped."
	if err := s.SayWithBackup(continuation, "", "", "Use Firefox to open https://unreplayed.example/"); err != nil {
		t.Fatal(err)
	}
	now := until(t, s, "resumed", rested)
	if now.State != Waiting || now.Result != "done" || len(now.Words) != 1 || now.Words[0] != continuation {
		t.Fatalf("resume: %+v", now)
	}
	if calls.Load() != 11 {
		t.Fatal(calls.Load())
	}
}
