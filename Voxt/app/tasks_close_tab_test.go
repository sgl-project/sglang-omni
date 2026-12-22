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
