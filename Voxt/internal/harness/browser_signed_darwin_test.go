package harness

import (
	"bytes"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"
)

// signedSession runs the installed runtime with a home of its own and a model
// that answers as model says.
func signedSession(t *testing.T, cfg Config, model http.HandlerFunc) *Session {
	t.Helper()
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
	t.Setenv("PATH", "/usr/bin:/bin:/usr/sbin:/sbin")
	for _, key := range []string{"HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"} {
		t.Setenv(key, "")
	}
	cfg.Dir, cfg.Home = filepath.Join(home, "work"), filepath.Join(home, "sdk")
	for _, dir := range []string{cfg.Dir, cfg.Home} {
		if err := os.Mkdir(dir, 0700); err != nil {
			t.Fatal(err)
		}
	}
	server := httptest.NewServer(model)
	t.Cleanup(server.Close)
	cfg.Approve, cfg.Bare, cfg.Command, cfg.Verify = true, true, []string{bin}, VerifyDesktop
	cfg.BaseURL, cfg.Model, cfg.Env = server.URL+"/v1", "local-fixture", []string{CompatibleKeyEnv + "=fixture"}
	s := New(cfg)
	t.Cleanup(s.Close)
	return s
}

// Open, read, click and send in Chrome, each step with the facts the user
// decides by. The pages are local, so every step asks.
func TestSignedHarnessBrowserFacts(t *testing.T) {
	var mu sync.Mutex
	var sent []string
	pages := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/html; charset=utf-8")
		switch r.URL.Path {
		case "/list":
			io.WriteString(w, `<h1>Reports</h1><p id=shown>page one</p><button onclick="fetch('/deleted')">Delete all</button>
				<button onclick="document.getElementById('shown').textContent='page two'">Next page</button>`)
		case "/mail":
			io.WriteString(w, `<form><input name=from aria-label=From value=sender@example.invalid><input name=to aria-label=To value=team@example.invalid>
				<input name=subject aria-label=Subject value=Demo><textarea name=body aria-label=Body>See you at three.</textarea>
				<button type=button onclick="fetch('/outbox',{method:'POST',body:new URLSearchParams(new FormData(this.form))})">Send</button></form>`)
		default:
			body, _ := io.ReadAll(r.Body)
			mu.Lock()
			sent = append(sent, r.URL.Path+" "+string(body))
			mu.Unlock()
		}
	}))
	defer pages.Close()
	step := func(action, path string, more ...string) map[string]string {
		args := map[string]string{"action": action, "url": pages.URL + path, "description": "Test step"}
		for i := 0; i+1 < len(more); i += 2 {
			args[more[i]] = more[i+1]
		}
		return args
	}
	steps := []map[string]string{
		step("open", "/list"),
		step("click", "/list", "element", "1", "label", "Delete all", "changes", "yes"),
		step("click", "/list", "element", "2", "label", "Next page", "changes", "no"),
		step("read", "/list"),
		step("open", "/mail"),
		step("click", "/mail", "element", "5", "label", "Send", "changes", "yes"),
	}
	seen := map[int]string{2: "page one", 3: "The user declined this step.", 5: "page two", 6: `\"Subject\"`, 7: "Delivery unconfirmed"}
	calls := 0
	s := signedSession(t, Config{Computer: true}, func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		calls++
		if want := seen[calls]; !bytes.Contains(body, []byte(want)) {
			t.Errorf("request %d has no %q: %s", calls, want, body[max(0, len(body)-1500):])
		}
		if calls > len(steps) {
			streamDispatchFixture(w, calls, "", nil, 110)
			return
		}
		streamDispatchFixture(w, calls, "voxt_browser", steps[calls-1], 110)
	})
	say(t, s, "用 Chrome 打开报告")
	var asked []string
	answered := ""
	deadline := time.After(75 * time.Second)
	now := s.Snapshot()
	for ; !rested(now); now = s.Snapshot() {
		if now.State == Asking && now.Asks[0].ID != answered {
			a := now.Asks[0]
			step := a.Op
			if a.Facts.Line {
				step += " line"
			}
			asked = append(asked, step)
			if a.Origin != pages.URL || !a.Facts.Verified || a.Verdict.Offer {
				t.Errorf("%+v", a)
			}
			if a.Mail != nil && *a.Mail != (MailReview{From: "sender@example.invalid", To: "team@example.invalid", Subject: "Demo", Body: "See you at three."}) {
				t.Errorf("%+v", a.Mail)
			}
			if err := s.Allow(a.ID, step != "click line"); err != nil {
				t.Fatal(err)
			}
			answered = a.ID
			continue
		}
		select {
		case <-s.Changes():
		case <-deadline:
			t.Fatalf("timed out after %d requests, asked %q", calls, asked)
		}
	}
	if want := []string{"open", "click line", "click", "read", "open", "mail_send line"}; now.Result != "done" || !slices.Equal(asked, want) {
		t.Fatalf("%s %s, asked %q", now.State, now.Reason, asked)
	}
	mu.Lock()
	defer mu.Unlock()
	if slices.ContainsFunc(sent, func(s string) bool { return strings.HasPrefix(s, "/deleted") }) || !slices.Contains(sent, "/outbox from=sender%40example.invalid&to=team%40example.invalid&subject=Demo&body=See+you+at+three.") {
		t.Fatalf("sent %q", sent)
	}
}
