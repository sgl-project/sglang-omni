package main

import (
	"bytes"
	"encoding/json"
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

func TestTaskMailRecoveryAfterFailedFollowUp(t *testing.T) {
	a, _, _ := newTestApp(t)
	start := time.Now()
	item := &taskItem{id: "draft", snap: harness.Snapshot{Started: start, State: harness.Waiting, Result: "To: A\nSubject: Day\n\nOriginal"}}
	a.tasks.items = append(a.tasks.items, item)
	e := taskMailEdit{id: item.id, source: item.snap.Result, turn: start, draft: taskMailDraft{To: "Ann", Subject: "Day", Body: "Local only"}}
	a.updateTaskMail(e, false)
	turn := start.Add(time.Minute)
	item.record(harness.Snapshot{State: harness.Working, Started: turn, Words: []string{"check it"}})
	if item.currentMail() != nil {
		t.Fatal("exposed earlier draft during follow-up")
	}
	failure := harness.Snapshot{State: harness.Failed, Reason: harness.ReasonNetwork, Started: turn, Words: []string{"check it"}}
	item.record(failure)
	got := item.currentMail()
	if got == nil || got.draft != e.draft || item.currentAnswer().copyText() != e.draft.Body {
		t.Fatal("lost local edits")
	}
	view := buildTaskViewState(i18n.CurrentTranslator(), a.taskInput(item, time.Now()))
	if view.Result == nil || view.Result.Mail == nil || *view.Result.Mail != e.draft || view.CanInsert || view.CanContinue || view.Problem.Button != "Review before retrying" {
		t.Fatal("missing recovered card")
	}
	next := *got
	next.draft.Body = "Revised locally"
	next.draft.To = "revised@example.invalid"
	a.updateTaskMail(next, false)
	// A delayed callback from the other view has the same task, source and
	// turn but predates the recipient change.
	stale := *got
	stale.draft.Subject = "Late change"
	a.updateTaskMail(stale, false)
	if latest := item.currentMail(); latest == nil || latest.draft != next.draft {
		t.Fatal("stale same-turn edit replaced revised recipients")
	}
	a.updateTaskMail(e, false)
	if item.currentAnswer().pasteText() != next.draft.Body {
		t.Fatal("stale edit callback")
	}
	saved, err := json.Marshal(item.saved(time.Now()))
	if err != nil || bytes.Contains(saved, []byte(e.draft.Body)) || bytes.Contains(saved, []byte(next.draft.Body)) {
		t.Fatal("persisted local edits")
	}
	item.record(harness.Snapshot{Started: turn.Add(time.Minute), State: harness.Waiting, Result: "Done"})
	if item.currentMail() != nil || item.mailEdit != nil {
		t.Fatal("draft leaked into a successful turn")
	}
}
