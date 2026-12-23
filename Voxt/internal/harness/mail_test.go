package harness

import "testing"

func TestMailReasons(t *testing.T) {
	for _, tc := range []struct {
		input, reason string
		want          bool
	}{
		{`{"action":"open","url":"https://mail.google.com/"}`, "voxt-mail-login", false},
		{`{"action":"read","url":"https://mail.google.com.evil.invalid/"}`, "voxt-mail-login", false},
		{`{"action":"read","url":"https://mail.google.com/"}`, "voxt-mail-login", true},
		{`{"action":"read","url":"https://outlook.live.com/mail/"}`, "voxt-mail-resume", false},
		{`{"action":"read","url":"https://outlook.live.com/mail/"}`, "voxt-mail-login", true},
		{`{"action":"click"}`, `voxt-mail-send:{"from":"a+test@example.invalid","to":"a","body":"Hello"}`, true},
		{`{"action":"click"}`, `voxt-mail-send:{"to":"a","body":"Hello"}`, false},
		{`{"action":"click"}`, `voxt-mail-send:{"from":"a@x.invalid,b@x.invalid","to":"a","body":"Hello"}`, false},
		{`{"action":"click"}`, `voxt-mail-send:{"from":"a@x.invalid\n","to":"a","body":"Hello"}`, false},
		{`{"action":"read"}`, `voxt-mail-send:{"from":"a@example.invalid","to":"a","body":"Hello"}`, false},
		{`{"action":"click"}`, `voxt-mail-send:{"from":"a@example.invalid","to":"a\nb","body":"Hello"}`, false},
	} {
		a := Ask{Step: Step{Input: tc.input}}
		if a.browserReason(tc.reason) != tc.want {
			t.Errorf("%+v", tc)
		}
	}
}
