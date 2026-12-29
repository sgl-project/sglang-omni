package harness

import (
	"bytes"
	"encoding/json"
	"strings"
	"testing"
)

func TestPendingPermissionIdentity(t *testing.T) {
	for _, conflict := range []bool{false, true} {
		var out bytes.Buffer
		p := &process{conn: newConn(&out)}
		s := New(Config{ID: "main"})
		s.snap.State = Working
		s.used("main", "one", "bash", `{"command":"pwd"}`, true)
		m := incoming{ID: json.RawMessage("42"), Params: json.RawMessage(`{"sessionId":"main","callId":"one","toolName":"bash"}`)}
		s.askPermission(p, m)
		id := s.snap.Asks[0].ID
		s.askPermission(p, m)
		if len(s.snap.Asks) != 1 || s.snap.Asks[0].ID != id || out.Len() != 0 {
			t.Fatalf("duplicate: %+v %s", s.snap.Asks, out.String())
		}
		if conflict {
			m.Params = json.RawMessage(`{"callId":"other"}`)
			s.askPermission(p, m)
			if !strings.Contains(out.String(), "rejected") {
				t.Fatal("conflicting RPC was not refused")
			}
		} else {
			var result event
			result.Event.Type = "tool/result"
			result.Event.Data.Message.ToolCallID = "one"
			result.SessionID = "helper"
			s.take(result)
			if len(s.snap.Asks) != 1 || s.snap.Steps[0].Done {
				t.Fatal("a helper consumed the main request")
			}
			result.SessionID = "main"
			s.take(result)
			if !s.snap.Steps[0].Done || out.Len() != 0 {
				t.Fatal("finished call received a decision")
			}
		}
		if len(s.asks) != 0 || len(s.snap.Asks) != 0 || s.snap.State != Working || s.Allow(id, true) != ErrNoAsk {
			t.Fatal("stale approval remained active")
		}
	}
}

func TestComputerConsentBoundToCall(t *testing.T) {
	for _, enabled := range []bool{false, true} {
		var out bytes.Buffer
		p := &process{conn: newConn(&out)}
		s := New(Config{Computer: enabled, ID: "main"})
		s.snap.State = Working
		s.used("main", "one", "voxt_computer", `{"app":"com.apple.Safari","action":"read"}`, true)
		for i, reason := range []string{"bad", "voxt-action", "voxt-session:Allow computer use to launch if needed, read, capture, and control Safari?"} {
			out.Reset()
			m := incoming{ID: json.RawMessage("42"), Params: json.RawMessage(`{"sessionId":"main","callId":"one","toolName":"voxt_computer","reason":"` + reason + `"}`)}
			s.askPermission(p, m)
			if !enabled || i == 0 {
				if len(s.snap.Asks) != 0 || !strings.Contains(out.String(), "rejected") {
					t.Fatal("untrusted request escaped")
				}
				continue
			}
			if len(s.snap.Asks) != 1 || s.snap.Asks[0].ComputerConsent != strings.TrimPrefix(reason, "voxt-session:") {
				t.Fatalf("%+v", s.snap.Asks)
			}
			s.withdrawPermission(s.snap.Asks[0].ID)
		}
	}
}

// The words a plugin of an earlier version used say nothing any more.
func TestTaskBrowserNeedsFacts(t *testing.T) {
	for _, enabled := range []bool{false, true} {
		for reason, asks := range map[string]int{
			"voxt-action": 0, "voxt-browser-action": 0, "voxt-browser-read:https://example.org": 0,
			openFacts("https://example.org", false): 1,
		} {
			f := newFactsSession(t, Config{Computer: enabled, ID: "main"})
			f.ask("main", "one", "voxt_browser", `{"action":"open","url":"https://example.org/"}`, reason)
			if !enabled {
				asks = 0
			}
			if len(f.s.snap.Asks) != asks || strings.Contains(f.out.String(), "rejected") == (asks == 1) {
				t.Errorf("%s with %t: %+v %s", reason, enabled, f.s.snap.Asks, f.out.String())
			}
		}
	}
}

func TestMailReadNeedsPluginAndMainCall(t *testing.T) {
	const read = `{"app":"com.apple.mail","action":"read"}`
	for _, tc := range []struct {
		session, input, reason string
		grant                  bool
	}{
		{"main", read, "voxt-mail-read", true},
		{"main", read, "voxt-action", false},
		{"child", read, "voxt-mail-read", false},
		{"main", `{"app":"com.apple.mail","action":"invoke"}`, "voxt-mail-read", false},
		{"main", `{"app":"com.apple.Safari","action":"read"}`, "voxt-mail-read", false},
	} {
		f := newFactsSession(t, Config{Computer: true, ID: "main"})
		f.ask(tc.session, "one", "voxt_computer", tc.input, tc.reason)
		s, out := f.s, &f.out
		if tc.reason == "voxt-mail-read" && !tc.grant {
			if len(s.snap.Asks) != 0 || !strings.Contains(out.String(), "rejected") {
				t.Fatalf("accepted %+v", tc)
			}
		} else if len(s.snap.Asks) != 1 || s.snap.Asks[0].MailRead != tc.grant {
			t.Fatalf("%+v: %+v", tc, s.snap.Asks)
		}
	}
}
