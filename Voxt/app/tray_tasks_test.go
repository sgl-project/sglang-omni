package main

import (
	"strings"
	"testing"

	"github.com/egoist/mygo"
	"github.com/egoist/mygo/ui"
)

func TestTrayBackgroundTask(t *testing.T) {
	r := newPanelRig(t)
	a := r.a
	a.setSessionsOn(true)
	r.speak("prepare draft")
	a.tasks.quick = true
	frames(r.tt)
	if !r.view().Quick || len(r.view().Sessions) != 0 {
		t.Fatal("expected a compact preview")
	}
	r.key(0, ui.KeyEnter)
	if len(a.tasks.items) != 1 || a.panelVisible() || a.taskListening() != "" {
		t.Fatal("quick send should disappear and release the next recording")
	}
	item := a.tasks.items[0]
	var row *mygo.MenuItem
	for _, m := range a.trayItems() {
		if m.Label == "Background tasks" {
			row = m.Submenu[0]
		}
	}
	if row == nil || row.Disabled || !strings.Contains(row.Label, "Working") {
		t.Fatalf("no running task in tray: %+v", row)
	}
	row.Click(row, nil)
	frames(r.tt)
	if !a.panelVisible() || !a.panel.open || a.panel.current != item.id || a.taskListening() != item.id || !r.has("Stop") {
		t.Fatalf("could not reopen: %q", r.tt.Texts())
	}
	a.panelFold()
	if !a.showTaskCapsule() || a.taskListening() != item.id {
		t.Fatal("folding the reopened task lost its recording target")
	}
	r.speak("include the appendix")
	r.key(0, ui.KeyEnter)
	if len(a.tasks.items) != 1 || len(item.run.(*fakeTask).said) != 2 {
		t.Fatal("follow-up did not use the original conversation")
	}
}

func TestBackgroundTaskMenuKeepsTarget(t *testing.T) {
	r := newPanelRig(t)
	a := r.a
	first := r.begin("first report")
	answer(a, first, "ready")
	a.panelFold()
	a.newPanelTask()
	second := r.begin("second report")
	a.panelFold()
	var rows []*mygo.MenuItem
	for _, m := range a.trayItems() {
		if m.Label == "Background tasks" {
			rows = m.Submenu
		}
	}
	if len(rows) != 4 || !strings.Contains(rows[0].Label, "Working") {
		t.Fatalf("task menu: %+v", rows)
	}
	// A completion while the menu is open does not change the selected ID.
	answer(a, second, "ready")
	rows[1].Click(rows[1], nil)
	frames(r.tt)
	if !a.panel.open || a.panel.current != first.id {
		t.Fatalf("wrong task: %q", a.panel.current)
	}
	a.panelFold()
	a.forgetTask(second)
	rows[0].Click(rows[0], nil)
	if a.panel.open {
		t.Fatal("opened a different task from a stale menu")
	}
}

func TestTaskDraftKeepsBackgroundResult(t *testing.T) {
	r := newPanelRig(t)
	a := r.a
	r.speak("prepare draft")
	a.tasks.quick = true
	frames(r.tt)
	if !a.tasksUI.draftFocused {
		t.Fatal("preview editor did not get focus")
	}
	r.key(0, ui.KeyEnter)
	item := a.tasks.items[0]
	answer(a, item, "finished")
	if len(a.panel.result.rows) != 1 {
		t.Fatal("missing background result")
	}
	r.speak("another draft")
	a.pruneTaskResults()
	if !a.showTaskCapsule() || len(a.panel.result.rows) != 1 || a.panel.result.rows[0].id != item.id {
		t.Fatal("new draft discarded the background result")
	}
	a.openTaskResult(item.id)
	frames(r.tt)
	if len(a.panel.result.rows) != 0 || item.background || a.panel.current != item.id {
		t.Fatal("opening result did not restore the conversation")
	}
}
