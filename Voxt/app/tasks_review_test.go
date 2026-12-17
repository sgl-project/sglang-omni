package main

import (
	"os"
	"testing"
	"time"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/harness"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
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
	if a.tasks.to != item.id || a.tasksUI.draft != "not yet sent" {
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
	item.dir = r.a.homeDir + "/Documents/Tasks"
	r.change(item, func(s *harness.Snapshot) {
		s.State = harness.Asking
		s.Asks = []harness.Ask{{ID: "file", Step: harness.Step{Tool: "write", Input: `{"file_path":"../notes.txt"}`}}}
	})
	allow, found := r.tt.Find("Allow once")
	if !found || allow.X+allow.W >= send.X || !r.has("~/Documents") {
		t.Fatalf("approval: send=%+v allow=%+v %q", send, allow, r.tt.Texts())
	}
}
