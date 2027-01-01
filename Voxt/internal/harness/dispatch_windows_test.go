package harness

import (
	"bytes"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
	"time"
)

// TestSignedHarnessOnWindows runs a task in the installed DeepSeek Harness
// with a local model: it reads one file and writes another, the plugin
// answers on its pipe, and a write outside the task folder is asked about.
func TestSignedHarnessOnWindows(t *testing.T) {
	if os.Getenv("VOXTNEW_TEST_SIGNED_HARNESS") != "1" {
		t.Skip("opt in with DeepSeek Harness installed")
	}
	bin, err := FindRuntime(filepath.Join(os.Getenv("LOCALAPPDATA"), "Programs"))
	if err != nil {
		t.Fatal(err)
	}
	// Outside the task folder and the temporary folder, which tasks may
	// write to: a folder of the user's own (not AppData, which a packaged
	// test runner sees elsewhere).
	user, err := os.UserHomeDir()
	if err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct {
		name string
		deny bool
	}{{name: "read-write"}, {name: "outside-plain"}, {name: "shell"}, {name: "shell-rewrite"}, {name: "outside-allow"}, {name: "outside-deny", deny: true},
		{name: "read-outside"}, {name: "read-outside-deny", deny: true}, {name: "read-private"}} {
		t.Run(tc.name, func(t *testing.T) {
			home := t.TempDir()
			work, sdk := filepath.Join(home, "work"), filepath.Join(home, "sdk")
			for _, dir := range []string{work, sdk} {
				if err := os.Mkdir(dir, 0o700); err != nil {
					t.Fatal(err)
				}
			}
			marker := "synthetic-doc-b74089"
			// A private file of the user's: Voxt finds their home as the system says.
			setHome(t, home)
			secret := filepath.Join(home, ".ssh", "id_test")
			if err := os.MkdirAll(filepath.Dir(secret), 0o700); err != nil {
				t.Fatal(err)
			}
			if err := os.WriteFile(secret, []byte("private-key-4417"), 0o600); err != nil {
				t.Fatal(err)
			}
			profile, err := os.MkdirTemp(user, "voxt-task-test-")
			if err != nil {
				t.Fatal(err)
			}
			t.Cleanup(func() { _ = os.RemoveAll(profile) })
			note, outside := filepath.Join(work, "note.txt"), filepath.Join(profile, "outside.txt")
			for _, path := range []string{note, outside} {
				if err := os.WriteFile(path, []byte(marker), 0o600); err != nil {
					t.Fatal(err)
				}
			}
			var calls atomic.Int32
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				n := int(calls.Add(1))
				body, _ := io.ReadAll(r.Body)
				if r.URL.Path != "/v1/chat/completions" || r.Header.Get("Authorization") != "Bearer fixture" {
					t.Errorf("unexpected model request %d", n)
					http.Error(w, "stop", http.StatusBadRequest)
					return
				}
				switch {
				case tc.name == "read-write" && n == 1:
					streamDispatchFixture(w, n, "read", map[string]string{"file_path": note}, 110)
				case tc.name == "read-write" && n == 2:
					if !bytes.Contains(body, []byte(marker)) {
						t.Error("read result missing")
					}
					streamDispatchFixture(w, n, "write", map[string]string{"file_path": "report.md", "content": marker}, 110)
				case tc.name == "shell" && n == 1:
					streamDispatchFixture(w, n, "pwsh", map[string]string{"description": "Run a test command", "command": "Set-Content made.txt task-42-ok; Get-Content made.txt; Get-Content '" + secret + "'; Get-Content '" + outside + "'; Set-Content '" + outside + "' updated"}, 110)
				case tc.name == "shell" && n == 2:
					// It ran in the task folder, and the container kept it there: it
					// read neither a private file nor another of the user's.
					result := body[max(0, bytes.LastIndex(body, []byte(`"role":"tool"`))):]
					if !bytes.Contains(result, []byte("task-42-ok")) || !bytes.Contains(result, []byte("denied")) ||
						bytes.Contains(result, []byte("private-key-4417")) || bytes.Contains(result, []byte(marker)) {
						t.Errorf("command result: %.1200s", result)
					}
					streamDispatchFixture(w, n, "", nil, 110)
				case tc.name == "shell-rewrite" && n == 1:
					streamDispatchFixture(w, n, "pwsh", map[string]string{"description": "Rewrite a note", "command": "Set-Content note.txt updated -NoNewline"}, 110)
				case tc.name == "outside-plain" && n == 1:
					streamDispatchFixture(w, n, "write", map[string]string{"file_path": outside, "content": "updated"}, 110)
				case tc.name == "outside-plain" && n == 2:
					// Told how to ask, as the sandbox tells it for a command.
					if !bytes.Contains(body[max(0, bytes.LastIndex(body, []byte(`"role":"tool"`))):], []byte("danger-full-access")) {
						t.Error("the model was not told how to ask for the write")
					}
					streamDispatchFixture(w, n, "", nil, 110)
				case strings.HasPrefix(tc.name, "read-outside") && n == 1:
					streamDispatchFixture(w, n, "read", map[string]string{"file_path": outside}, 110)
				case strings.HasPrefix(tc.name, "read-outside") && n == 2:
					result := body[max(0, bytes.LastIndex(body, []byte(`"role":"tool"`))):]
					if bytes.Contains(result, []byte(marker)) == tc.deny {
						t.Errorf("an outside file read %t after the user said %t", !tc.deny, !tc.deny)
					}
					streamDispatchFixture(w, n, "", nil, 110)
				case tc.name == "read-private" && n == 1:
					streamDispatchFixture(w, n, "read", map[string]string{"file_path": secret}, 110)
				case tc.name == "read-private" && n == 2:
					if result := body[max(0, bytes.LastIndex(body, []byte(`"role":"tool"`))):]; bytes.Contains(result, []byte("private-key-4417")) || !bytes.Contains(result, []byte("unavailable")) {
						t.Error("a task read a private file")
					}
					streamDispatchFixture(w, n, "", nil, 110)
				case tc.name != "read-write" && n == 1:
					streamDispatchFixture(w, n, "write", map[string]string{"file_path": outside, "content": "updated", "sandbox_permissions": "danger-full-access", "justification": "Update one test document."}, 110)
				case tc.name == "outside-allow" && n == 2:
					// The approved write looks at its own file, and only that one.
					if result := body[max(0, bytes.LastIndex(body, []byte(`"role":"tool"`))):]; bytes.Contains(result, []byte(`"isError":true`)) || bytes.Contains(result, []byte("Error:")) {
						t.Errorf("the approved write failed: %.400s", result)
					}
					streamDispatchFixture(w, n, "", nil, 110)
				default:
					streamDispatchFixture(w, n, "", nil, 110)
				}
			}))
			defer server.Close()
			s := New(Config{
				Dir: work, Home: sdk, Approve: true, Bare: true,
				Command: []string{bin}, Verify: VerifyDesktop,
				BaseURL: server.URL + "/v1", Model: "local-fixture", Env: []string{CompatibleKeyEnv + "=fixture"},
			})
			defer s.Close()
			say(t, s, "Update the test document.")
			deadline := time.NewTimer(90 * time.Second)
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
						t.Fatalf("timeout after %d requests: %s", calls.Load(), s.p.stderr())
					}
				}
			}
			now := wait()
			if tc.name == "outside-allow" || tc.name == "outside-deny" || strings.HasPrefix(tc.name, "read-outside") {
				tool := "write"
				if strings.HasPrefix(tc.name, "read-") {
					tool = "read"
				}
				if len(now.Asks) != 1 || now.Asks[0].Step.Tool != tool {
					t.Fatalf("missing %s approval in %s", tool, now.State)
				}
				if err := s.Allow(now.Asks[0].ID, !tc.deny); err != nil {
					t.Fatal(err)
				}
				now = wait()
			}
			var answer status
			s.wait(func() { answer, err = s.p.plugin(2*time.Second, "status", now.ID, "") })
			if err != nil || !answer.OK {
				t.Fatalf("plugin status: %+v, %v", answer, err)
			}
			s.Close()
			if now.State != Waiting || now.Result != "done" {
				t.Fatalf("unexpected result %s/%s %v", now.State, now.Reason, now.Err)
			}
			want, path := marker, filepath.Join(work, "report.md")
			switch tc.name {
			case "shell":
				want, path = "task-42-ok\r\n", filepath.Join(work, "made.txt")
				if b, err := os.ReadFile(outside); err != nil || string(b) != marker {
					t.Errorf("a command wrote outside the task folder: %q, %v", b, err)
				}
			case "shell-rewrite":
				want, path = "updated", note
				// The original stays, also when a command changed the file.
				kept, _ := filepath.Glob(filepath.Join(work, ".trash", "*", "note.txt"))
				if len(kept) != 1 {
					t.Fatalf("originals: %q", kept)
				}
				if b, err := os.ReadFile(kept[0]); err != nil || string(b) != marker {
					t.Errorf("original: %q (%v)", b, err)
				}
			}
			if strings.HasPrefix(tc.name, "read-outside") || tc.name == "read-private" {
				if len(now.Asks) != 0 {
					t.Errorf("still asking: %+v", now.Asks)
				}
				return
			}
			if tc.name != "read-write" && !strings.HasPrefix(tc.name, "shell") {
				path = outside
			}
			if tc.name == "outside-allow" {
				want = "updated"
			}
			if b, err := os.ReadFile(path); err != nil || string(b) != want {
				t.Errorf("%s: %q, %v", path, b, err)
			}
		})
	}
}
