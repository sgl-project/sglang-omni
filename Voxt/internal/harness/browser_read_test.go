package harness

import (
	"bytes"
	"encoding/json"
	"strings"
	"testing"
)

func TestBrowserReadApproval(t *testing.T) {
	const site = "https://mail.google.com"
	const read = `{"action":"read","url":"https://mail.google.com/mail/u/0/#inbox","description":"Check inbox"}`
	for _, tc := range []struct{ name, input, reason, session, want string }{
		{"read", read, browserReadPrefix + site, "main", site},
		{"first part", `{"part":"1",` + read[1:], browserReadPrefix + site, "main", site},
		{"legacy", read, "voxt-browser-action", "main", ""},
		{"login", read, "voxt-sign-in:" + site, "main", "reject"},
		{"resume", read, "voxt-signed-in:" + site, "main", "reject"},
		{"helper", read, browserReadPrefix + site, "helper", ""},
		{"different", read, browserReadPrefix + "https://example.org", "main", "reject"},
		{"suffix", read, browserReadPrefix + site + ".example.org", "main", "reject"},
		{"port", read, browserReadPrefix + site + ":444", "main", "reject"},
		{"click", strings.Replace(read, "read", "click", 1), browserReadPrefix + site, "main", "reject"},
		{"fill", strings.Replace(read, "read", "fill", 1), browserReadPrefix + site, "main", "reject"},
		{"open", strings.Replace(read, "read", "open", 1), browserReadPrefix + site, "main", site},
		{"click", strings.Replace(read, "read", "click", 1), browserReadPrefix + site, "main", "reject"},
		{"duplicate", `{"action":"click",` + read[1:], browserReadPrefix + site, "main", "reject"},
		{"unknown", `{"value":"x",` + read[1:], browserReadPrefix + site, "main", "reject"},
		{"credentials", strings.Replace(read, "//", "//user@", 1), browserReadPrefix + site, "main", "reject"},
		{"http", strings.Replace(read, "https", "http", 1), browserReadPrefix + "http://mail.google.com", "main", ""},
		{"password", strings.Replace(read, "mail/u/0/#inbox", "password", 1), browserReadPrefix + site, "main", ""},
		{"token", strings.Replace(read, "#inbox", "?token=sample", 1), browserReadPrefix + site, "main", ""},
		{"next page", strings.Replace(read, "mail/u/0/#inbox", "authors?p=2", 1), browserReadPrefix + site, "main", site},
		{"authorize", strings.Replace(read, "mail/u/0/#inbox", "authorize", 1), browserReadPrefix + site, "main", ""},
		{"local", strings.Replace(read, "mail.google.com", "test.local", 1), browserReadPrefix + "https://test.local", "main", ""},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var out bytes.Buffer
			p := &process{conn: newConn(&out)}
			s := New(Config{ID: "main", Computer: true, Approve: true})
			s.snap.State = Working
			s.used(tc.session, "one", "voxt_browser", tc.input, true)
			params, err := json.Marshal(map[string]string{"sessionId": tc.session, "callId": "one", "toolName": "voxt_browser", "reason": tc.reason})
			if err != nil {
				t.Fatal(err)
			}
			s.askPermission(p, incoming{ID: json.RawMessage("1"), Params: params})
			if tc.want == "reject" {
				if len(s.snap.Asks) != 0 || !strings.Contains(out.String(), "rejected") {
					t.Fatalf("unexpected approval: %+v", s.snap.Asks)
				}
			} else if len(s.snap.Asks) != 1 || out.Len() != 0 || s.snap.Asks[0].BrowserOrigin != tc.want {
				t.Fatalf("asks: %+v, reply: %s", s.snap.Asks, out.String())
			}
		})
	}
}

func TestExtensionRoutesOnlyToChromePopup(t *testing.T) {
	const open = `{"action":"open","url":"https://example.org/"}`
	for _, tc := range []struct {
		name, input, session, reason string
		route                        bool
	}{
		{"open", open, "main", "voxt-extension-action", true},
		{"read", strings.Replace(open, "open", "read", 1), "main", "voxt-extension-action", true},
		{"helper", open, "helper", "voxt-extension-action", false},
		{"other mode", open, "main", "voxt-browser-action", false},
		{"click", strings.Replace(open, "open", "click", 1), "main", "voxt-extension-action", false},
		{"query", strings.Replace(open, "org/", "org/?token=a", 1), "main", "voxt-extension-action", false},
		{"duplicate", `{"action":"read",` + open[1:], "main", "voxt-extension-action", false},
		{"insecure", strings.Replace(open, "https", "http", 1), "main", "voxt-extension-action", false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var out bytes.Buffer
			s := New(Config{ID: "main", Computer: true, Approve: true, BrowserLabels: map[string]string{"extension": "true"}})
			s.snap.State = Working
			s.used(tc.session, "one", "voxt_browser", tc.input, true)
			params, err := json.Marshal(map[string]string{"sessionId": tc.session, "callId": "one", "toolName": "voxt_browser", "reason": tc.reason})
			if err != nil {
				t.Fatal(err)
			}
			s.askPermission(&process{conn: newConn(&out)}, incoming{ID: json.RawMessage("1"), Params: params})
			want := "rejected"
			if tc.route {
				want = "allowed-once"
			}
			if len(s.snap.Asks) != 0 || !strings.Contains(out.String(), want) {
				t.Fatalf("asks %v, reply %s", s.snap.Asks, out.String())
			}
		})
	}
}

func TestBrowserLinkEligibility(t *testing.T) {
	const site = "https://example.org"
	for raw, want := range map[string]bool{
		site + "/list?p=2": true, site + "/author/ana": true, site + "/oauth2?p=2": false, site + "/authorize": false, site + "/auth": false,
		site + "/list?token=a": false, site + "/list?p=2#top": false, site + "/list?p=" + strings.Repeat("x", 300): false, "http://example.org/list?p=2": false,
	} {
		ask := Ask{Matched: true, Step: Step{Input: `{"action":"open","url":"` + raw + `"}`}}
		scheme, _, _ := strings.Cut(raw, ":")
		if !ask.browserReason(browserLinkPrefix+scheme+"://example.org") || (ask.BrowserPage != "") != want {
			t.Errorf("%s: %+v", raw, ask)
		}
	}
	for _, input := range []string{`{"action":"read","url":"` + site + `/"}`, `{"action":"click","url":"` + site + `/"}`, `{"action":"open","url":"https://example.com/"}`} {
		ask := Ask{Matched: true, Step: Step{Input: input}}
		if ask.browserReason(browserLinkPrefix + site) {
			t.Errorf("accepted %s", input)
		}
	}
}

func TestBrowserOpenReadEligibility(t *testing.T) {
	for _, raw := range []string{"https://example.org/notes", "https://example.org/login", "https://example.org/?token=test", "http://example.org/", "https://localhost/", "https://example.org/#settings"} {
		ask := Ask{Matched: true, Step: Step{Input: `{"action":"open","url":"` + raw + `"}`}}
		if !ask.browserReason("voxt-browser-action") || (ask.BrowserPage != "") != (raw == "https://example.org/notes") {
			t.Errorf("%s: %+v", raw, ask)
		}
	}
}

// The user's own link opens without asking. Sharing its page does not.
func TestRequestedOpenStillAsksToShareThePage(t *testing.T) {
	const site = "https://example.org"
	for reason, asks := range map[string]int{"voxt-browser-action": 0, browserReadPrefix + site: 1} {
		var out bytes.Buffer
		p := &process{conn: newConn(&out)}
		s := New(Config{ID: "main", Computer: true, Approve: true})
		s.snap.State, s.snap.Words = Working, []string{"打开 " + site + "/page ，告诉我标题"}
		s.used("main", "one", "voxt_browser", `{"action":"open","url":"`+site+`/page"}`, true)
		params, err := json.Marshal(map[string]string{"sessionId": "main", "callId": "one", "toolName": "voxt_browser", "reason": reason})
		if err != nil {
			t.Fatal(err)
		}
		s.askPermission(p, incoming{ID: json.RawMessage("1"), Params: params})
		if len(s.snap.Asks) != asks || strings.Contains(out.String(), "allowed") == (asks == 1) {
			t.Errorf("%s: asks %+v, reply %s", reason, s.snap.Asks, out.String())
		}
	}
}
