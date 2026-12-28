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
	ask := harness.Ask{ID: "login", Op: "sign_in", Stage: "ask", Origin: "https://app.example.org", Step: harness.Step{Tool: "voxt_browser", Input: `{"action":"sign_in","url":"https://app.example.org/"}`}}
	show := func() {
		r.change(item, func(s *harness.Snapshot) { s.State, s.Asks = harness.Asking, []harness.Ask{ask} })
		if !r.view().Open || r.a.panel.keyed {
			t.Fatal("missing non-keyed panel")
		}
	}
	show()
	if !r.has("Sign in to app.example.org") || !r.has("Sign in and remember on this Mac") || !r.has("You can forget it in the settings.") || r.has("Send this email?") {
		t.Fatal(r.tt.Texts())
	}
	click(t, r.tt, "Sign in")
	ask.ID, ask.Stage, ask.Origin = "resume", "done", "https://login.example.com"
	show()
	if !r.has("Sign in to login.example.com") || r.has("Sign in to app.example.org") || !strings.Contains(strings.Join(r.tt.Texts(), "\n"), "https://login.example.com") {
		t.Fatal("the card hides where the window is", r.tt.Texts())
	}
	if r.has("The page still asks to sign in. Finish it in the Chrome window, then try again.") {
		t.Fatal(r.tt.Texts())
	}
	click(t, r.tt, "I’ve signed in")
	ask.ID, ask.Stage = "again", "again"
	show()
	if !r.has("The page still asks to sign in. Finish it in the Chrome window, then try again.") {
		t.Fatal(r.tt.Texts())
	}
	click(t, r.tt, "I’ve signed in")
	if !slices.Equal(run.did, []string{"allow login", "allow resume", "allow again"}) {
		t.Fatal(run.did)
	}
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
	if !slices.Equal(run.did, []string{"allow login", "allow resume", "allow again", "refuse web", "refuse direct"}) {
		t.Fatal(run.did)
	}
}

func TestTaskHTTPWarning(t *testing.T) {
	v := buildTaskAsk(i18n.CurrentTranslator(), harness.Ask{Step: harness.Step{Tool: "voxt_browser", Input: `{"action":"click","url":"http://example.org","label":"Submit"}`}}, taskStateInput{})
	if !strings.Contains(v.Warning, "not encrypted") || !strings.Contains(v.Warning, "submit") {
		t.Fatal(v.Warning)
	}
}

func TestTaskMailApprovalResize(t *testing.T) {
	r := newPanelRig(t)
	a := r.a
	a.setSessionsOn(true)
	item := r.begin("send a message")
	a.panel.win.area = ovTestArea
	a.resizeTaskCard(cardEdgeBottom, 0, -180)
	a.endTaskResize()
	r.change(item, func(s *harness.Snapshot) {
		s.State = harness.Asking
		s.Asks = []harness.Ask{{ID: "send", Step: harness.Step{Tool: "send_mail", Input: `{"to":["test@example.org"],"body":"hi"}`}}}
	})
	_, before := a.panelFace()
	a.resizeTaskCard(cardEdgeBottom, 0, -180)
	_, dragging := a.panelFace()
	a.endTaskResize()
	_, after := a.panelFace()
	if before != 540 || dragging != before || after != before {
		t.Fatalf("mail approval heights before, during and after resize: %d, %d, %d", before, dragging, after)
	}
	a.resizeTaskCard(cardEdgeBottom, 0, 30)
	a.endTaskResize()
	if _, taller := a.panelFace(); taller != before+30 {
		t.Fatalf("larger mail approval height: %d", taller)
	}
}
