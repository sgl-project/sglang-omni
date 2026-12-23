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

func TestRequestedBrowserOpen(t *testing.T) {
	const link = "https://www.youtube.com/watch?v=jNQXAC9IVRw"
	for _, tc := range []struct {
		label, words, action, raw string
		auto                      bool
	}{
		{"loopback", "打开 https://127.0.0.1:8443", "open", "https://127.0.0.1:8443", false},
		{"private", "打开 https://test.local", "open", "https://test.local", false},
		{"sensitive", "打开 https://example.org/?token=demo", "open", "https://example.org/?token=demo", false},
		{"fragment", "打开 https://example.org/#demo", "open", "https://example.org/#demo", false},
		{"public", "打开 https://example.org/docs", "open", "https://example.org/docs", true},
		{"path secret", "打开 https://example.org/reset/demo", "open", "https://example.org/reset/demo", false},
		{"local IPv6", "打开 https://[::1]/", "open", "https://[::1]/", false},
		{"intranet", "打开 https://intranet/", "open", "https://intranet/", false},
		{"video token", "打开 " + link + "&token=demo", "open", link + "&token=demo", false},
		{"video", "请打开 " + link + "，播放视频", "open", link, true},
		{"no space", "打开" + link, "open", link, true},
		{"english", "Open " + link, "open", link, true},
		{"negated", "不要打开 " + link, "open", link, false},
		{"quoted", "把 " + link + " 写进邮件", "open", link, false},
		{"unknown", "播放视频", "open", link, false},
		{"prefix", "打开 " + link + "&list=other", "open", link, false},
		{"different", "打开 " + link, "open", link + "&list=other", false},
		{"nested", "打开 https://example.org/?next=" + link, "open", link, false},
		{"read", "打开 " + link, "read", link, false},
		{"fill", "打开 " + link, "fill", link, false},
		{"submit", "打开 " + link, "click", link, false},
		{"credentials", "打开 https://user@example.org", "open", "https://user@example.org", false},
		{"insecure", "打开 http://example.org", "open", "http://example.org", false},
	} {
		t.Run(tc.label, func(t *testing.T) {
			var out bytes.Buffer
			p := &process{conn: newConn(&out)}
			s := New(Config{Computer: true, ID: "main"})
			s.snap.State = Working
			s.snap.Words = []string{link, tc.words}
			input, _ := json.Marshal(map[string]string{"action": tc.action, "url": tc.raw})
			s.used("main", "browser", "voxt_browser", string(input), true)
			s.askPermission(p, incoming{ID: json.RawMessage("1"), Params: json.RawMessage(`{"sessionId":"main","callId":"browser","toolName":"voxt_browser","reason":"voxt-browser-action"}`)})
			if tc.auto {
				if len(s.snap.Asks) != 0 || !strings.Contains(out.String(), "allowed-once") {
					t.Fatalf("not opened: %s %+v", out.String(), s.snap.Asks)
				}
			} else if len(s.snap.Asks) != 1 || out.Len() != 0 {
				t.Fatalf("expected confirmation: %s", out.String())
			}
		})
	}
}

func TestMissingBrowserNeverAutoOpens(t *testing.T) {
	for _, reason := range []string{"voxt-browser-missing", "voxt-browser-safari"} {
		var out bytes.Buffer
		p := &process{conn: newConn(&out)}
		s := New(Config{Computer: true, ID: "main"})
		s.snap.State = Working
		s.snap.Words = []string{"Open https://example.org/"}
		s.used("main", "browser", "voxt_browser", `{"action":"open","url":"https://example.org/"}`, true)
		s.askPermission(p, incoming{ID: json.RawMessage("1"), Params: json.RawMessage(`{"sessionId":"main","callId":"browser","toolName":"voxt_browser","reason":"` + reason + `"}`)})
		if out.Len() != 0 || len(s.snap.Asks) != 1 || s.snap.Asks[0].BrowserMissing != (reason == "voxt-browser-missing") || s.snap.Asks[0].SafariOpen != (reason == "voxt-browser-safari") {
			t.Fatalf("%s %+v", out.String(), s.snap.Asks)
		}
	}
}

func TestPersonalBrowserAlwaysAsks(t *testing.T) {
	for _, url := range []string{"https://example.org/", "http://example.org/", "https://me@example.org/"} {
		var out bytes.Buffer
		p := &process{conn: newConn(&out)}
		s := New(Config{Computer: true, ID: "main"})
		s.snap.State = Working
		s.snap.Words = []string{"Open " + url}
		s.used("main", "browser", "voxt_browser", `{"action":"open_personal","url":"`+url+`"}`, true)
		s.askPermission(p, incoming{ID: json.RawMessage("1"), Params: json.RawMessage(`{"sessionId":"main","callId":"browser","toolName":"voxt_browser","reason":"voxt-browser-personal"}`)})
		if url == "https://example.org/" {
			if out.Len() != 0 || len(s.snap.Asks) != 1 || !s.snap.Asks[0].PersonalOpen {
				t.Fatal("missing explicit confirmation")
			}
		} else if len(s.snap.Asks) != 0 || out.Len() == 0 {
			t.Fatal("invalid handoff", url)
		}
	}
}

func TestSavedSiteApproval(t *testing.T) {
	for _, host := range []string{"github.com", "www.youtube.com", "x.com", "www.linkedin.com", "github.com.evil.invalid", "x.com:8443"} {
		var out bytes.Buffer
		p := &process{conn: newConn(&out)}
		s := New(Config{Computer: true, SiteRoot: "/fixture", ID: "main"})
		url := "https://" + host + "/"
		s.snap.State = Working
		s.snap.Words = []string{"Open " + url}
		s.used("main", "browser", "voxt_browser", `{"action":"open","url":"`+url+`"}`, true)
		s.askPermission(p, incoming{ID: json.RawMessage("1"), Params: json.RawMessage(`{"sessionId":"main","callId":"browser","toolName":"voxt_browser","reason":"voxt-browser-site"}`)})
		if host == "github.com.evil.invalid" || host == "x.com:8443" {
			if len(s.snap.Asks) != 0 || out.Len() == 0 {
				t.Fatal("untrusted host", host)
			}
		} else if len(s.snap.Asks) != 1 || s.snap.Asks[0].SavedSite == "" || out.Len() != 0 {
			t.Fatal("saved site must require approval", host)
		}
	}
}
