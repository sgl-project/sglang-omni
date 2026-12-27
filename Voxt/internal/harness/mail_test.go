package harness

import "testing"

func TestMailReasons(t *testing.T) {
	for _, tc := range []struct {
		input, reason string
		want          bool
	}{
		{`{"action":"read","url":"https://example.org/page"`, "voxt-browser-read:https://example.org", false},
		{`{"action":"read","url":"https://example.org/page"}{}`, "voxt-browser-read:https://example.org", false},
		{`{"action":"read","url":"https://EXAMPLE.org:443/page"}`, "voxt-browser-read:https://example.org", true},
		{`{"action":"read","url":"http://localhost:8200/page"}`, "voxt-browser-read:http://localhost:8200", true},
		{`{"action":"read","url":"https://example.org.evil.invalid/"}`, "voxt-browser-read:https://example.org", false},
		{`{"action":"read","url":"https://example.org:8443/"}`, "voxt-browser-read:https://example.org", false},
		{`{"action":"read","url":"https://user@example.org/"}`, "voxt-browser-read:https://example.org", false},
		{`{"action":"click","url":"https://example.org/"}`, "voxt-browser-read:https://example.org", false},
		{`{"action":"open","url":"https://mail.google.com/"}`, "voxt-mail-login", false},
		{`{"action":"read","url":"https://mail.google.com.evil.invalid/"}`, "voxt-mail-login", false},
		{`{"action":"read","url":"https://mail.google.com/"}`, "voxt-mail-login", true},
		{`{"action":"read","url":"https://outlook.live.com/mail/"}`, "voxt-mail-resume", true},
		{`{"action":"click"}`, `voxt-mail-send:{"to":"a","body":"Hello"}`, true},
		{`{"action":"read"}`, `voxt-mail-send:{"to":"a","body":"Hello"}`, false},
		{`{"action":"click"}`, `voxt-mail-send:{"to":"a\nb","body":"Hello"}`, false},
	} {
		a := Ask{Step: Step{Input: tc.input}}
		if a.browserReason(tc.reason) != tc.want {
			t.Errorf("%+v", tc)
		}
	}
}
