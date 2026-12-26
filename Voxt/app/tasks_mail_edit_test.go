package main

import (
	"net/url"
	"testing"
	"time"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/harness"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
)

func TestTaskMailInlineEdit(t *testing.T) {
	a, _, _ := newTestApp(t)
	item := &taskItem{id: "mail", snap: harness.Snapshot{State: harness.Waiting, Result: "To: a@example.invalid\nSubject: Demo\n\nFirst draft"}}
	a.tasks.items = append(a.tasks.items, item)
	tt := ui.NewTester(func(c *ui.Context) {
		v := buildTaskViewState(i18n.CurrentTranslator(), a.taskInput(item, time.Now()))
		taskAnswerBlock(c, a, &v.taskAnswerViewState, tok(c.Theme()).Text, nil)
	}, 360, 640)
	a.copyText = func(s string) error { tt.SetClipboard(s); return nil }
	frames(tt)
	click(t, tt, "Edit draft")
	const body = "确认计划 & 进度 + 50%\n第二段"
	click(t, tt, "Message body")
	tt.Key(ui.Cmd, ui.KeyA)
	frames(tt)
	tt.SetClipboard(body)
	tt.Key(ui.Cmd, ui.KeyV)
	frames(tt)
	tt.SetClipboard("")
	click(t, tt, "Copy body")
	if tt.Clipboard() != body {
		t.Fatalf("edited clipboard %q", tt.Clipboard())
	}
	click(t, tt, "Done")
	tt.SetClipboard("")
	a.copyTaskAnswer(item.id)
	if tt.Clipboard() != body || item.currentAnswer().pasteText() != body {
		t.Fatal("stale mail")
	}
	e := *item.currentMail()
	u, err := url.Parse(taskMailComposeURL(e.draft))
	if err != nil || u.Opaque != "a@example.invalid" || u.Query().Get("body") != "确认计划 & 进度 + 50%\r\n第二段" {
		t.Fatal(u, err)
	}
	e.draft.Subject = "subject\r\nCc: outsider@example.invalid"
	if taskMailComposeURL(e.draft) != "" {
		t.Fatal("header injection")
	}
	next := item.snap
	next.Started = time.Now()
	item.record(next)
	a.updateTaskMail(e, false)
	if item.currentMail() != nil || item.currentAnswer().pasteText() != "First draft" {
		t.Fatal("old edit leaked")
	}
}
