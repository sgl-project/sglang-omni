package main

import (
	"testing"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
)

func TestSessionAddChoice(t *testing.T) {
	r := newPanelRig(t)
	a := r.a
	a.setSessionsOn(true)
	item := r.begin("original")
	answer(a, item, "done")
	a.panelShowTask(item.id)
	frames(r.tt)
	click(t, r.tt, "New session")
	if a.panel.current != item.id || !a.tasksUI.sessions.sessionAddOpen || len(a.sessions()) != 1 {
		t.Fatal("opening the picker switched away")
	}
	r.key(0, ui.KeyEscape)
	if a.tasksUI.sessions.sessionAddOpen || !a.taskInFront() || a.panel.current != item.id {
		t.Fatal("Escape should only dismiss the picker")
	}
	click(t, r.tt, "New session")
	click(t, r.tt, "New task")
	if !a.taskInFront() || !a.panel.draft || a.panel.current != "" {
		t.Fatal("expected task draft")
	}
	a.tasksUI.draft = "keep this"
	frames(r.tt)
	click(t, r.tt, "New session")
	click(t, r.tt, "New task")
	if !a.taskInFront() || len(a.sessions()) != 1 || a.tasksUI.draft != "keep this" {
		t.Fatal("second plus left the task or lost its draft")
	}
	click(t, r.tt, "New session")
	click(t, r.tt, "New rewrite")
	if a.taskInFront() || !a.box.open || len(a.sessions()) != 2 {
		t.Fatal("expected Rewrite editor")
	}
	b := hudTester(a.boxView, 396, boxWinH)
	b.SetFocused(true)
	frames(b)
	click(t, b, "New session")
	b.ClickAt(80, 210)
	frames(b)
	if a.answer.ui.sessionAddOpen || !a.box.open || len(a.sessions()) != 2 {
		t.Fatal("outside click should only dismiss the picker")
	}
	click(t, b, "New session")
	b.Key(0, ui.KeyEscape)
	frames(b)
	if a.answer.ui.sessionAddOpen || !a.box.open {
		t.Fatal("Escape closed Rewrite")
	}
	click(t, b, "New session")
	a.hotkeyFired(proto.HotkeyEventParams{Binding: proto.HotkeyCancel})
	frames(b)
	if a.answer.ui.sessionAddOpen || !a.box.open {
		t.Fatal("cancel shortcut closed Rewrite")
	}

	click(t, b, "New session")
	click(t, b, "New task")
	if !a.taskInFront() || a.tasksUI.draft != "keep this" || len(a.sessions()) != 2 || len(*r.runs) != 1 {
		t.Fatal("did not restore task draft")
	}
}

func TestSessionAddRewriteOnly(t *testing.T) {
	r := newPanelRig(t)
	a := r.a
	a.setSessionsOn(true)
	setTasksOn(a, false)
	a.boxIn(panelNotes)
	b := hudTester(a.boxView, boxWinW, boxWinH)
	click(t, b, "New session")
	if !a.box.open || len(a.sessions()) != 2 || a.answer.ui.sessionAddOpen {
		t.Fatal("disabled Tasks changed the ordinary +")
	}
}

func TestSessionAddSharedHeader(t *testing.T) {
	r := newPanelRig(t)
	a := r.a
	a.setSessionsOn(true)
	a.boxIn(panelNotes)
	a.newSession()
	a.newTaskSession()
	item := r.begin("report")
	answer(a, item, "done")
	a.panelShowTask(item.id)
	a.panel.win.area = ovTestArea
	f := a.panelFrame()
	r.tt.SetSize(f.Width, f.Height)
	checkMenu := func(b *ui.Tester) {
		t.Helper()
		frames(b)
		const clear = "Clear all sessions…"
		if _, ok := b.Find(clear); ok {
			t.Fatal("clear action outside More")
		}
		click(t, b, "More")
		if _, ok := b.Find(clear); !ok {
			t.Fatal("clear action missing from More")
		}
		click(t, b, "More")
	}
	checkMenu(r.tt)
	a.switchSession(a.slot)
	a.box.area = ovTestArea
	if g := a.boxFrame(); g != f {
		t.Fatalf("rewrite %v, task %v", g, f)
	}
	b := hudTester(a.boxView, f.Width, f.Height)
	checkMenu(b)
	compare := func() {
		t.Helper()
		for _, label := range []string{"Sessions", "New session", "More", "Close"} {
			x, ok := r.tt.Find(label)
			y, found := b.Find(label)
			if !ok || !found || x != y {
				t.Errorf("%s: task %v, rewrite %v", label, x, y)
			}
		}
	}
	compare()
	a.newTaskSession()
	if g := a.panelFrame(); g != f {
		t.Fatalf("draft %v, task %v", g, f)
	}
	frames(r.tt)
	compare()
}
