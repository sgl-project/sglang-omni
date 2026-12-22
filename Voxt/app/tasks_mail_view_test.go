package main

import (
	"testing"

	"github.com/egoist/mygo/ui"
)

type taskMailTestActions struct {
	tasksActions
	copied []string
}

func (a *taskMailTestActions) copyFeatureText(s string) {
	a.copied = append(a.copied, s)
}

func TestTaskMailCard(t *testing.T) {
	const to = "Anna <anna@example.org>, Sam <sam@example.org>"
	const subject = "Review the updated schedule for our next design meeting"
	const body = "Hello Anna and Sam,\n\n  Please review https://example.org/schedule\n\nThanks!"
	const raw = "To: " + to + "\nCc: team@example.org\nBcc: archive@example.org\nSubject: " + subject + "\n\n" + body
	for _, width := range []int{268, 460} {
		actions := &taskMailTestActions{}
		answer := taskAnswer(raw)
		tt := ui.NewTester(func(c *ui.Context) { taskAnswerBlock(c, actions, &answer, tok(c.Theme()).Text, nil) }, width, 680)
		frames(tt)
		for _, label := range []string{"Email draft", "To", to, "Cc", "team@example.org", "Bcc", "archive@example.org", "Subject", subject, "Copy body", "Copy subject", "Copy draft"} {
			b, ok := tt.Find(label)
			if !ok || b.W <= 0 || b.X < 0 || b.X+b.W > float32(width)+1 {
				t.Fatalf("width %d, label %q bounds %+v, texts %q", width, label, b, tt.Texts())
			}
		}
		if !has(tt, "Hello Anna and Sam,") || hasExact(tt, "Send") || len(actions.copied) != 0 {
			t.Fatal("draft must be a read-only preview", tt.Texts())
		}
		click(t, tt, "Copy body")
		click(t, tt, "Copy subject")
		click(t, tt, "Copy draft")
		if len(actions.copied) != 3 || actions.copied[0] != body || actions.copied[1] != subject || actions.copied[2] != raw || len(tt.OpenedURLs()) != 0 {
			t.Fatalf("copied %q, opened %q", actions.copied, tt.OpenedURLs())
		}
	}
}

func TestTaskMailCardNoCopies(t *testing.T) {
	const raw = "To: Alex\nSubject: Lunch\n\nTomorrow?"
	actions := &taskMailTestActions{}
	answer := taskAnswer(raw)
	tt := ui.NewTester(func(c *ui.Context) { taskAnswerBlock(c, actions, &answer, tok(c.Theme()).Text, nil) }, 268, 380)
	frames(tt)
	if hasExact(tt, "Cc") || hasExact(tt, "Bcc") {
		t.Fatal(tt.Texts())
	}
	click(t, tt, "Copy draft")
	if len(actions.copied) != 1 || actions.copied[0] != raw {
		t.Fatal(actions.copied)
	}
}
