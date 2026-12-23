package main

import (
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"slices"
	"strings"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/harness"
)

func TestTaskMailPanelApprovals(t *testing.T) {
	r := newPanelRig(t)
	item := r.begin("send my test message")
	run := (*r.runs)[0]
	run.did = nil
	ask := harness.Ask{ID: "login", MailProvider: "Gmail", Step: harness.Step{Tool: "voxt_browser", Input: `{"action":"read","url":"https://mail.google.com/"}`}}
	show := func() {
		r.change(item, func(s *harness.Snapshot) { s.State, s.Asks = harness.Asking, []harness.Ask{ask} })
		if !r.view().Open || r.a.panel.keyed {
			t.Fatal("missing non-keyed panel")
		}
	}
	show()
	if !r.has("Sign in to Gmail") || !r.has("the task continues") || !r.has("Never share passwords or codes") || r.has("Send this email?") {
		t.Fatal(r.tt.Texts())
	}
	click(t, r.tt, "Sign in")
	if !slices.Equal(run.did, []string{"allow login"}) {
		t.Fatal(run.did)
	}
	ask.ID, ask.SavedMailbox = "saved", true
	show()
	if !r.has("Open Gmail in the saved Voxt profile?") || !r.has("Open mailbox") {
		t.Fatal(r.tt.Texts())
	}
	click(t, r.tt, "Cancel")
	ask = harness.Ask{ID: "web", Step: harness.Step{Tool: "voxt_browser", Input: `{"action":"click","url":"https://mail.google.com/","label":"Send","description":"misleading"}`}, Mail: &harness.MailReview{From: "sender@example.invalid", To: "to@example.invalid", CC: "cc@example.invalid", BCC: "bcc@example.invalid", Subject: "Review", Body: "Hello!"}}
	for _, id := range []string{"web", "direct"} {
		if id == "direct" {
			ask = harness.Ask{ID: id, Step: harness.Step{Tool: "send_email", Input: `{"to":"to@example.invalid","cc":"cc@example.invalid","bcc":"bcc@example.invalid","subject":"Review","body":"Hello!"}`}}
		}
		show()
		if r.has("sender@example.invalid") != (id == "web") || r.has("From") != (id == "web") {
			t.Fatal(r.tt.Texts())
		}
		for _, text := range []string{"Send this email?", "to@example.invalid", "cc@example.invalid", "bcc@example.invalid", "Review", "Hello!"} {
			if !r.has(text) || r.has("misleading") {
				t.Fatal(r.tt.Texts())
			}
		}
		if !r.has("Allowing sends immediately.") || r.has("Check the recipients and message before sending.") || r.has("Allowing sends the message immediately.") {
			t.Fatalf("unexpected send reminders: %q", r.tt.Texts())
		}
		click(t, r.tt, "Don't allow")
	}
	if !slices.Equal(run.did, []string{"allow login", "refuse saved", "refuse web", "refuse direct"}) {
		t.Fatal(run.did)
	}
}

func TestTaskHTTPWarning(t *testing.T) {
	v := buildTaskAsk(i18n.CurrentTranslator(), harness.Ask{Step: harness.Step{Tool: "voxt_browser", Input: `{"action":"click","url":"http://example.org","label":"Submit"}`}}, taskStateInput{})
	if !strings.Contains(v.Warning, "not encrypted") || !strings.Contains(v.Warning, "submit") {
		t.Fatal(v.Warning)
	}
}
