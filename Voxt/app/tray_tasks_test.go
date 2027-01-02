package main

import (
	"strings"
	"testing"

	"github.com/egoist/mygo"
	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/harness"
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

func TestQuickTaskFollowUp(t *testing.T) {
	r := newPanelRig(t)
	a := r.a
	r.speak("first report")
	a.tasks.quick = true
	r.key(0, ui.KeyEnter)
	item := a.tasks.items[0]
	if !item.background {
		t.Fatal("expected background task")
	}
	a.talkToTask(item.id)
	a.tasksUI.draft = "append a table"
	a.sendTask()
	frames(r.tt)
	if item.background || a.taskListening() != item.id {
		t.Fatal("Follow up did not restore the recording target")
	}
	r.speak("one more line")
	if a.tasks.to != item.id {
		t.Fatal("speech went to a new task")
	}
}

func TestManualTaskAfterQuickDraft(t *testing.T) {
	for _, fold := range []bool{false, true} {
		r := newPanelRig(t)
		a := r.a
		r.speak("keep my draft")
		a.tasks.quick = true
		if fold {
			a.panelFold()
		}
		a.newPanelTask()
		frames(r.tt)
		if a.tasksUI.draft != "keep my draft" || r.view().Quick {
			t.Errorf("fold %v: manual task inherited shortcut mode or lost text", fold)
		}
		a.sendTask()
		if len(a.tasks.items) != 1 || a.tasks.items[0].background || !a.panel.open {
			t.Errorf("fold %v: manual send did not stay open", fold)
		}
	}
}

func TestFoldedQuickQuestion(t *testing.T) {
	r := newPanelRig(t)
	a := r.a
	r.speak("make a file")
	a.tasks.quick = true
	r.key(0, ui.KeyEnter)
	item := a.tasks.items[0]
	r.change(item, func(s *harness.Snapshot) {
		s.State = harness.Asking
		s.Asks = []harness.Ask{{ID: "q", Questions: []harness.Question{{ID: "name", Text: "Which name?"}}}}
	})
	a.panelFold()
	if !a.panelVisible() || a.panel.current != item.id || !a.showTaskCapsule() {
		t.Fatal("folded question has no capsule")
	}
	a.reopenTaskPanel()
	frames(r.tt)
	if !a.panel.open || a.panel.current != item.id || !r.has("Which name?") {
		t.Fatal("question was not reachable")
	}
}

func TestQuickTaskEnterAndClick(t *testing.T) {
	for _, via := range []string{"Enter", "Send"} {
		t.Run(via, func(t *testing.T) {
			r := newPanelRig(t)
			a := r.a
			r.speak("prepare a report")
			a.tasks.quick = true
			frames(r.tt)
			if via == "Enter" {
				r.key(0, ui.KeyEnter)
			} else {
				click(t, r.tt, "Send")
				frames(r.tt)
			}
			if len(a.tasks.items) != 1 || len(*r.runs) != 1 || len((*r.runs)[0].said) != 1 || (*r.runs)[0].said[0].words != "prepare a report" || !a.tasks.items[0].background || a.panel.open || a.tasksUI.draft != "" {
				t.Fatalf("expected exactly one background send, draft %q", a.tasksUI.draft)
			}
		})
	}
}

func TestBackgroundTaskMenuDuringSend(t *testing.T) {
	r := newPanelRig(t)
	a := r.a
	a.setSessionsOn(true)
	item := r.begin("first report")
	var dock *mygo.Menu
	old, hadMenu := setDockMenu, a.hasMenu
	setDockMenu = func(m *mygo.Menu) { dock = m }
	t.Cleanup(func() { setDockMenu, a.hasMenu = old, hadMenu })
	a.hasMenu = true
	a.buildTrayMenu()
	check := func(items []*mygo.MenuItem, sending bool) {
		t.Helper()
		for i, m := range items {
			if m.Label != "Background tasks" {
				continue
			}
			if (i > 0 && items[i-1].Type != mygo.MenuItemSeparator) || i+1 >= len(items) || items[i+1].Type != mygo.MenuItemSeparator {
				t.Error("background group missing separator")
			}
			if len(m.Submenu) != 3 {
				t.Fatalf("expected task, separator and All tasks, got %d", len(m.Submenu))
			}
			for _, row := range m.Submenu {
				if row.Type != mygo.MenuItemSeparator && row.Disabled != sending {
					t.Errorf("sending=%v, %q disabled=%v", sending, row.Label, row.Disabled)
				}
			}
			return
		}
		t.Fatal("missing background tasks")
	}
	a.setTaskSending(item, true)
	check(a.trayItems(), true)
	check(dock.Items(), true)
	a.setTaskSending(item, false)
	check(a.trayItems(), false)
	check(dock.Items(), false)
}
