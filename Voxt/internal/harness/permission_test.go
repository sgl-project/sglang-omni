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

func TestTaskBrowserRequiresExplicitApproval(t *testing.T) {
	for _, enabled := range []bool{false, true} {
		var out bytes.Buffer
		p := &process{conn: newConn(&out)}
		s := New(Config{Computer: enabled, ID: "main", Approve: false})
		s.snap.State = Working
		s.used("main", "browser", "voxt_browser", `{"action":"click","label":"Send"}`, true)
		for _, reason := range []string{"voxt-action", "voxt-browser-action"} {
			out.Reset()
			s.askPermission(p, incoming{ID: json.RawMessage("1"), Params: json.RawMessage(`{"sessionId":"main","callId":"browser","toolName":"voxt_browser","reason":"` + reason + `"}`)})
			if enabled && reason == "voxt-browser-action" {
				if len(s.snap.Asks) != 1 || out.Len() != 0 {
					t.Fatal("browser skipped approval")
				}
			} else if len(s.snap.Asks) != 0 || !strings.Contains(out.String(), "rejected") {
				t.Fatal("unexpected approval")
			}
		}
	}
}
