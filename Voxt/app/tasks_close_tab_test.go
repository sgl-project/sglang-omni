package main

import (
	"testing"

	"github.com/egoist/mygo/ui"
)

func TestTaskPanelCloseTabKeepsHistory(t *testing.T) {
	r := newPanelRig(t)
	a := r.a
	first, second := r.begin("first"), r.begin("second")
	answer(a, first, "ready")
	a.panelShowTask(second.id)
	frames(r.tt)
	r.key(ui.Cmd, ui.KeyW)
	if len(a.panel.ids) != 2 {
		t.Fatal("hid a running task")
	}
	answer(a, second, "finished")
	a.panelShowTask(second.id)
	frames(r.tt)
	r.key(ui.Cmd, ui.KeyW)
	if len(a.panel.ids) != 1 || a.panel.current != first.id || a.task(second.id) != second {
		t.Fatalf("close failed: %+v", a.panel)
	}
	frames(r.tt)
	click(t, r.tt, "Close task tab")
	if a.panelVisible() || a.task(first.id) != first {
		t.Fatal("last tab stayed open or lost history")
	}
	a.navigate(tasksPath)
	a.panelShowTask(second.id)
	if !a.panel.open || a.panel.current != second.id {
		t.Fatal("cannot reopen from history")
	}
}

func TestTaskPanelCloseTabParksDraft(t *testing.T) {
	r := newPanelRig(t)
	a := r.a
	item := r.begin("plan")
	answer(a, item, "ready")
	a.panelShowTask(item.id)
	a.tasks.to, a.tasksUI.draft = item.id, "unsent follow-up"
	a.panel.draft = true
	frames(r.tt)
	r.key(ui.Cmd, ui.KeyW)
	if a.panelVisible() || a.tasksUI.draft != "" {
		t.Fatal("draft stayed in the composer after closing")
	}
	a.navigate(tasksPath)
	a.panelShowTask(item.id)
	if a.tasks.to != item.id || a.tasksUI.draft != "unsent follow-up" {
		t.Fatal("lost the follow-up or attached it to another task")
	}
}

func TestTaskPanelCloseTabSpacing(t *testing.T) {
	r := newPanelRig(t)
	item := r.begin("hihi")
	answer(r.a, item, "finished")
	r.a.panelShowTask(item.id)
	frames(r.tt)
	title, found := r.tt.Find("hihi")
	closeTab, ok := r.tt.Find("Close task tab")
	if !found || !ok {
		t.Fatal("missing title or close button")
	}
	gap := closeTab.X - title.X - title.W
	t.Logf("title %+v, close %+v, gap %v", title, closeTab, gap)
	if gap < 0 || gap > 2 || closeTab.W < 20 || closeTab.H < 20 {
		t.Fatal("close target must sit next to the title without overlapping it")
	}
	r.tt.Move(title.X+title.W/2, title.Y+title.H/2)
	frames(r.tt)
	if hovered, ok := r.tt.Find("Close task tab"); !ok || hovered != closeTab {
		t.Fatal("hover moved the close button")
	}
}

func TestTaskPanelDismissCapsule(t *testing.T) {
	r := newPanelRig(t)
	a := r.a
	first, second := r.begin("one"), r.begin("two")
	answer(a, first, "ready")
	frames(r.tt)
	if _, found := r.tt.Find("Close"); found {
		t.Fatal("offered dismissal while another task was running")
	}
	answer(a, second, "done")
	a.panelShowTask(first.id)
	a.tasks.to, a.tasksUI.draft, a.panel.draft = first.id, "unsent", true
	a.panelFold()
	frames(r.tt)
	click(t, r.tt, "Close")
	if a.panelVisible() || a.panel.open || a.task(first.id) != first || a.task(second.id) != second {
		t.Fatal("capsule remained or history was removed")
	}
	a.navigate(tasksPath)
	a.panelShowTask(first.id)
	if a.tasks.to != first.id || a.tasksUI.draft != "unsent" {
		t.Fatal("dismissal lost the draft")
	}
}

func TestTaskCloseHistoryReturnsToNewDraft(t *testing.T) {
	r := newPanelRig(t)
	a := r.a
	item := r.begin("history")
	answer(a, item, "done")
	a.newPanelTask()
	a.tasksUI.draft = "leave this here"
	a.panelShowTask(item.id)
	frames(r.tt)
	r.key(ui.Cmd, ui.KeyW)
	if !a.panelVisible() || !a.panel.draft || !a.panel.keyed || a.panel.current != "" || a.tasksUI.draft != "leave this here" || len(a.panel.ids) != 0 {
		t.Fatal("closing the history tab did not return to the new task")
	}
}
