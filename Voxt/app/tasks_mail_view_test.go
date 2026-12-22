package main

import (
	"bytes"
	"image"
	"image/draw"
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
		for _, label := range []string{"Email draft", "To", to, "Cc", "team@example.org", "Bcc", "archive@example.org", "Subject", subject, "Copy body", "Copy subject", "Copy recipients", "Copy Cc", "Copy Bcc"} {
			b, ok := tt.Find(label)
			if !ok || b.W <= 0 || b.X < 0 || b.X+b.W > float32(width)+1 {
				t.Fatalf("width %d, label %q bounds %+v, texts %q", width, label, b, tt.Texts())
			}
		}
		if !has(tt, "Hello Anna and Sam,") || hasExact(tt, "Send") || len(actions.copied) != 0 {
			t.Fatal("draft must be a read-only preview", tt.Texts())
		}
		for i, pair := range [][2]string{{"Copy recipients", to}, {"Copy Cc", "team@example.org"}, {"Copy Bcc", "archive@example.org"}, {"Copy subject", subject}, {"Copy body", body}} {
			click(t, tt, pair[0])
			if len(actions.copied) != i+1 || actions.copied[i] != pair[1] || len(tt.OpenedURLs()) != 0 {
				t.Fatalf("%s copied %q, opened %q", pair[0], actions.copied, tt.OpenedURLs())
			}
		}
	}
}

func TestTaskMailPasteFields(t *testing.T) {
	const body = "  大家好，\n\n  演示改到下午三点。\n谢谢！"
	answer := taskAnswer("收件人：team@example.invalid\n主题：周五的演示安排\n\n" + body)
	a, _, _ := newTestApp(t)
	var pasted string
	tt := ui.NewTester(func(c *ui.Context) {
		ui.Column(c).Children(func() {
			taskAnswerBlock(c, a, &answer, tok(c.Theme()).Text, nil)
			ui.TextArea(c.Key("compose"), &pasted).Label("Compose").Lines(4, 8)
		})
	}, 330, 540)
	a.copyText = func(s string) error { tt.SetClipboard(s); return nil }
	frames(tt)
	if hasExact(tt, "Cc") || hasExact(tt, "Bcc") || hasExact(tt, "Copy draft") {
		t.Fatal(tt.Texts())
	}
	for _, pair := range [][2]string{{"Copy recipients", "team@example.invalid"}, {"Copy subject", "周五的演示安排"}, {"Copy body", body}} {
		click(t, tt, pair[0])
		click(t, tt, "Compose")
		tt.Key(ui.Cmd, ui.KeyA)
		frames(tt)
		tt.Key(ui.Cmd, ui.KeyV)
		frames(tt)
		if pasted != pair[1] || tt.Clipboard() != pair[1] {
			t.Fatalf("%s clipboard %q pasted %q", pair[0], tt.Clipboard(), pasted)
		}
	}
}

// Hovering a header reveals just its own icon without changing the text bounds.
func TestTaskMailHeaderHover(t *testing.T) {
	answer := taskAnswer("To: test@example.invalid\nSubject: Lunch\n\nTomorrow?")
	tt := ui.NewTester(func(c *ui.Context) { taskAnswerBlock(c, &taskMailTestActions{}, &answer, tok(c.Theme()).Text, nil) }, 320, 300)
	frames(tt)
	pixels := func(label string) []byte {
		b, ok := tt.Find(label)
		if !ok {
			t.Fatal(label)
		}
		r := image.Rect(int(b.X), int(b.Y), int(b.X+b.W), int(b.Y+b.H))
		buf := image.NewRGBA(r)
		draw.Draw(buf, r, tt.Image(), r.Min, draw.Src)
		return buf.Pix
	}
	idle, body := pixels("Copy recipients"), pixels("Copy body")
	addr, _ := tt.Find("test@example.invalid")
	tt.Move(addr.X+3, addr.Y+5)
	frames(tt)
	if bytes.Equal(idle, pixels("Copy recipients")) || !bytes.Equal(body, pixels("Copy body")) {
		t.Fatal("hover should only reveal the header button")
	}
	b, _ := tt.Find("Copy recipients")
	tt.Move(b.X+b.W/2, b.Y+b.H/2)
	frames(tt)
	if bytes.Equal(idle, pixels("Copy recipients")) {
		t.Fatal("icon disappeared under pointer")
	}
	tt.Move(1, 1)
	frames(tt)
	after, _ := tt.Find("test@example.invalid")
	if !bytes.Equal(idle, pixels("Copy recipients")) || after != addr {
		t.Fatal("header did not return to rest")
	}
}
