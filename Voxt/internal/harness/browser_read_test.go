package harness

import (
	"bytes"
	"encoding/json"
	"strings"
	"testing"
)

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

// The plugin finds the control by its id or its label.
func TestClickByIDOrLabel(t *testing.T) {
	for control, want := range map[string]bool{
		`,"element":"3"`: true, `,"label":"Next"`: true, `,"element":"3","label":"next "`: true,
		"": false, `,"element":""`: false, `,"changes":"no"`: false,
	} {
		a := Ask{Matched: true, Step: Step{Tool: "voxt_browser", Input: `{"action":"click","url":"https://example.org/a"` + control + `}`}}
		if got := a.takeFacts(clickFacts("https://example.org", "", "")); got != want || got && a.Control != "Next" {
			t.Errorf("%s: %v %q", control, got, a.Control)
		}
	}
}
