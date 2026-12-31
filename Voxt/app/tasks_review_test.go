package main

import (
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/harness"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
	"github.com/sgl-project/sglang-omni/Voxt/internal/overlay/layout"
)

func TestTaskSearchKeepsMatches(t *testing.T) {
	a, tt, _ := newTasksApp(t)
	item := send(t, a, tt, "unique title")
	answer(a, item, "ready")
	a.tasksUI.query = "unique"
	for range 2 {
		a.talkToTask(item.id)
		if v := a.tasksPageModel(time.Now()); v.NoMatch != "" || len(v.Tasks) != 1 {
			t.Errorf("matching follow-up hidden: %q", v.NoMatch)
		}
		a.talkToTask("")
	}
	a.tasksUI.query = "absent"
	a.talkToTask(item.id)
	if a.tasksPageModel(time.Now()).NoMatch == "" {
		t.Error("an unrelated pinned draft counted as a match")
	}
}

func TestTaskResultDuringSearch(t *testing.T) {
	a, tt, _ := newTasksApp(t)
	answer(a, send(t, a, tt, "previous"), "old")
	a.tasksUI.query = "previous"
	item := send(t, a, tt, "different")
	if !hasExact(tt, "Stop") {
		t.Fatal("search hid Stop")
	}
	answer(a, item, "purple")
	frames(tt)
	if !has(tt, "purple") || a.tasksUI.query != "previous" {
		t.Fatal("result vanished or search was cleared")
	}
	a.tasksLeft()
	if got := flatTasks(a.tasksPageModel(time.Now())); len(got) != 1 || got[0].Title != "previous" {
		t.Fatal("new result leaked past page visit")
	}
}

func TestTaskSearchOpensPanel(t *testing.T) {
	a, tt, _ := newTasksApp(t)
	a.front = proto.App{PID: os.Getpid()}
	item := send(t, a, tt, "unique title")
	answer(a, item, "preview\nprivate second line")
	a.tasksLeft()
	a.tasksUI.query = "unique"
	frames(tt)
	if has(tt, "private second line") || hasExact(tt, "Copy") {
		t.Fatal("search expanded the conversation")
	}
	click(t, tt, "unique title")
	if !a.panelVisible() || !a.panel.open || a.panel.current != item.id {
		t.Fatal("click missed the conversation")
	}
	a.talkToTask(item.id)
	a.tasksUI.draft = "not yet sent"
	frames(tt)
	if hasExact(tt, "Send") || hasExact(tt, "Copy") {
		t.Fatal("two editors for the same conversation")
	}
	a.panelFold()
	if item.waitingDraft == nil || item.waitingDraft.text != "not yet sent" || a.tasksUI.draft != "" {
		t.Fatal("return lost the pending draft")
	}
	if a.panelVisible() || a.tasksUI.query != "unique" {
		t.Fatal("closing did not return to search")
	}
}

func TestTaskPanelManualSend(t *testing.T) {
	r := newPanelRig(t)
	a := r.a
	a.newPanelTask()
	a.tasksUI.draft = "write notes"
	frames(r.tt)
	r.key(0, ui.KeyEnter)
	if len(a.tasks.items) != 1 || !a.panel.open || !r.has("Stop") {
		t.Fatal("first manual Send hid Stop")
	}
	item := a.tasks.items[0]
	for _, text := range []string{"three lines", "resume", "continue once more"} {
		a.talkToTask(item.id)
		a.tasksUI.draft = text
		frames(r.tt)
		r.key(0, ui.KeyEnter)
		if !a.panel.open || a.panel.current != item.id || !r.has("Stop") {
			t.Fatalf("%q folded the panel", text)
		}
		r.change(item, func(s *harness.Snapshot) { s.State = harness.Stopped; s.Ended = time.Now() })
	}
	frames(r.tt)
	r.key(0, ui.KeyEscape)
	if a.panel.open {
		t.Fatal("Escape did not close the panel")
	}
}

func TestNewDraftReopenedByCapsule(t *testing.T) {
	r := newPanelRig(t)
	a := r.a
	first := r.begin("first task")
	answer(a, first, "ready")
	a.newPanelTask()
	a.tasksUI.draft = "another task"
	frames(r.tt)
	r.key(0, ui.KeyEscape)
	if !a.panelVisible() || a.panel.open {
		t.Fatal("expected a capsule")
	}
	click(t, r.tt, r.view().Capsule.Text)
	if !a.panel.open || !a.panel.draft || a.tasksUI.draft != "another task" {
		t.Fatal("capsule did not reopen the new draft")
	}
	r.key(0, ui.KeyEnter)
	if len(a.tasks.items) != 2 || !a.panel.open || !r.has("Stop") {
		t.Fatal("sending the reopened draft hid Stop")
	}
}

func TestTaskPanelPreviousUserMessage(t *testing.T) {
	r := newPanelRig(t)
	item := r.begin("start")
	r.a.reopenTaskPanel()
	r.change(item, func(s *harness.Snapshot) {
		s.State = harness.Stopped
		s.Words = append(s.Words, "two words", "three lines")
		s.Ended = time.Now()
	})
	before, ok := r.tt.Find("three lines")
	if !ok {
		t.Fatal("missing follow-up")
	}
	r.a.talkToTask(item.id)
	r.a.tasksUI.draft = "resume"
	r.a.sendTask()
	r.a.reopenTaskPanel()
	frames(r.tt)
	after, found := r.tt.Find("three lines")
	if !found || !r.has("two words") || after.X != before.X {
		t.Fatalf("follow-up moved: %+v -> %+v", before, after)
	}
}

func TestTaskApprovalSeparateFromSend(t *testing.T) {
	r := newPanelRig(t)
	r.speak("write outside")
	send, ok := r.tt.Find("Send")
	if !ok {
		t.Fatal("no Send")
	}
	r.key(0, ui.KeyEnter)
	item := r.a.tasks.items[0]
	item.dir = filepath.Join(r.a.homeDir, "Documents", "Tasks")
	r.change(item, func(s *harness.Snapshot) {
		s.State = harness.Asking
		s.Asks = []harness.Ask{{ID: "file", Step: harness.Step{Tool: "write", Input: `{"file_path":"../notes.txt"}`}}}
	})
	allow, found := r.tt.Find("Allow once")
	if !found || allow.X+allow.W >= send.X || !r.has(filepath.Join("~", "Documents")) {
		t.Fatalf("approval: send=%+v allow=%+v %q", send, allow, r.tt.Texts())
	}
}

func TestTaskListDraft(t *testing.T) {
	a, tt, runs := newTasksApp(t)
	a.front = proto.App{PID: os.Getpid()}
	item := send(t, a, tt, "draft owner")
	answer(a, item, "done")
	a.tasksUI.query = "owner"
	panel := openListedTask(t, a, tt, item)
	mic, ok := panel.Find("Record")
	if !ok {
		t.Fatal("missing task editor")
	}
	panel.ClickAt(mic.X+10, mic.Y-25)
	frames(panel)
	panel.Type("unsent")
	frames(panel)
	a.tasks.selection.Text = "context"
	click(t, panel, "Close")
	for range 2 {
		if !has(tt, "Draft") || hasExact(tt, "Copy") || hasExact(tt, "unsent") {
			t.Fatalf("draft did not collapse to a marked row: %q", tt.Texts())
		}
		click(t, tt, "draft owner")
		if !a.panel.overList() || !a.panel.draft || a.tasks.to != item.id || a.tasksUI.draft != "unsent" || a.tasks.selection.Text != "context" || len((*runs)[0].said) != 1 {
			t.Fatal("reopening a draft lost its owner or sent the words")
		}
		a.panelFold()
	}
	a.talkToTask(item.id)
	click(t, tt, "Show less")
	if !hasExact(tt, "Draft") || a.tasks.to != "" || item.waitingDraft == nil || item.waitingDraft.text != "unsent" {
		t.Fatal("Show less lost the draft or failed to collapse it")
	}
}

func TestTaskListPanelResult(t *testing.T) {
	a, tt, _ := newTasksApp(t)
	a.front = proto.App{PID: os.Getpid()}
	old := send(t, a, tt, "QA-C")
	answer(a, old, "old result")
	frames(tt)
	search, found := tt.Find("Search tasks")
	settings, gear := tt.Find("Vocode settings")
	start, button := tt.Find("New task")
	if !found || !gear || !button || search.X >= settings.X || settings.X >= start.X || settings.Y > 50 {
		t.Fatalf("task header: search %v settings %v new %v", search, settings, start)
	}
	click(t, tt, "New task")
	if !a.panel.draft || !a.panel.open || a.tasks.to != "" {
		t.Fatal("new task did not open a fresh composer")
	}
	a.panelFold()
	a.tasksUI.query = "QA-C"
	answer(a, send(t, a, tt, "RT-17"), "page result")
	panel := openListedTask(t, a, tt, old)
	click(t, panel, "New task")
	panel.Type("RT-19")
	frames(panel)
	click(t, panel, "Send")
	item := a.tasks.items[0]
	if item.title() != "RT-19" || !has(tt, "RT-19") {
		t.Fatal("missing task while working")
	}
	answer(a, item, "panel result")
	if !has(tt, "panel result") || !has(tt, "page result") || !has(tt, "old result") || a.tasksUI.query != "QA-C" {
		t.Fatal("panel result disappeared under an active filter")
	}
	a.panelFold()
	if !has(tt, "panel result") {
		t.Fatal("closing the panel removed the new result")
	}
	click(t, tt, "Search tasks")
	tt.Type("x")
	frames(tt)
	if a.tasksUI.query == "QA-C" || has(tt, "panel result") || has(tt, "page result") {
		t.Fatal("results outlived the search")
	}
}

func TestTaskListDirectSend(t *testing.T) {
	a, tt, _ := newTasksApp(t)
	item := send(t, a, tt, "direct send")
	if !hasExact(tt, "Stop") || hasExact(tt, "Follow up") {
		t.Error("running task needs a compact row with Stop")
	}
	answer(a, item, "short preview\nsecond line")
	if !has(tt, "short preview") || has(tt, "second line") || hasExact(tt, "Copy") || hasExact(tt, "Follow up") {
		t.Fatalf("page repeated the conversation: %q", tt.Texts())
	}
	click(t, tt, "direct send")
	if !a.panel.overList() || a.panel.current != item.id || !a.panelVisible() {
		t.Fatal("row did not open its panel")
	}
}

// Follow the same row into the floating conversation as a user would.
func openListedTask(t *testing.T, a *app, list *ui.Tester, item *taskItem) *ui.Tester {
	t.Helper()
	click(t, list, item.title())
	if !a.panelVisible() || !a.panel.overList() || a.panel.current != item.id {
		t.Fatal("task row did not open the requested conversation")
	}
	panel := ui.NewTester(func(c *ui.Context) {
		state := a.taskPanelModel(time.Now())
		taskPanelView(c, &state, a, &a.tasksUI, taskPanelLook{Radius: 16, Alpha: 0.92})
	}, panelCardW+2*layout.Pad, panelCardH+2*layout.Pad)
	panel.SetFocused(true)
	frames(panel)
	return panel
}

func TestTaskListKeepsNewDraftAcrossHistory(t *testing.T) {
	a, tt, runs := newTasksApp(t)
	a.front = proto.App{PID: os.Getpid()}
	item := send(t, a, tt, "old conversation")
	answer(a, item, "done")
	a.tasksUI.draft = "unsent new task"
	a.tasks.selection.Text = "private context"
	a.tasks.field = "original"
	draft := a.currentTaskDraft()
	for range 2 {
		panel := openListedTask(t, a, tt, item)
		if a.currentTaskDraft() != (waitingTaskDraft{}) {
			t.Fatal("new task leaked into history")
		}
		click(t, panel, "Close")
		if a.currentTaskDraft() != draft || a.tasks.to != "" || len(*runs) != 1 || len((*runs)[0].said) != 1 {
			t.Fatal("closing history lost or sent the new draft")
		}
	}
}
