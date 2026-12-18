package main

import (
	"context"
	"slices"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/harness"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
)

func TestTasksStopBeforeFollowUpDelivery(t *testing.T) {
	a, tt, runs := newTasksApp(t)
	item := send(t, a, tt, "first")
	a.talkToTask(item.id)
	a.tasksUI.draft = "continue writing"
	finish := holdTaskPosts(a)
	a.sendTask()
	a.stopTask(item.id)
	// The runtime completes the stop before the queued UI callback.
	change(a, item, func(s *harness.Snapshot) { s.State = harness.Stopped })
	finish()
	if got := (*runs)[0].said; len(got) != 1 || a.tasksUI.draft != "continue writing" || a.tasks.sending || item.sending {
		t.Fatalf("stop followed by another send: %v, draft=%q", got, a.tasksUI.draft)
	}
	a.sendTask()
	if len((*runs)[0].said) != 2 || (*runs)[0].said[1].words != "continue writing" {
		t.Fatal("could not explicitly resend the retained draft")
	}
}

func TestTasksQuitBeforeFirstDelivery(t *testing.T) {
	a, _, runs := newTasksApp(t)
	finish := holdTaskPosts(a)
	a.tasksUI.draft = "first"
	a.sendTask()
	a.quitting = true
	a.closeTasks()
	finish()
	if len(*runs) != 0 || a.tasks.sending {
		t.Fatalf("created %d runtimes after quitting", len(*runs))
	}
}

func TestTasksQuitRejectsSetup(t *testing.T) {
	a, r := newFirstRunApp(t)
	old := installHarness
	defer func() { installHarness = old }()
	attempted := make(chan struct{}, 1)
	installHarness = func(context.Context, string, string, func(int64, int64)) error {
		attempted <- struct{}{}
		return harness.ErrDownload
	}
	a.quitting = true
	a.fixTask("", taskFixSetup)
	r.drain(func() bool { return !a.tasks.setup.busy })
	if len(attempted) != 0 {
		t.Fatal("installation started after quit")
	}
}

func TestTasksMissingFollowUpTarget(t *testing.T) {
	a, tt, _ := newTasksApp(t)
	a.taskSpoken("rewrite this", "text", panelNotes, "original-field", "")
	item := send(t, a, tt, a.tasksUI.draft)
	answer(a, item, "New text")
	if !a.canInsertTask(item) {
		t.Fatal("missing original target")
	}
	a.taskSpoken("make that shorter", "", proto.App{}, "", item.id)
	a.sendTask()
	answer(a, item, "Short")
	if a.canInsertTask(item) {
		t.Fatal("speech without a usable input field reused a previous target")
	}
}

func TestTasksSleepSkipsPendingSend(t *testing.T) {
	a, tt, runs := newTasksApp(t)
	first := send(t, a, tt, "first")
	answer(a, first, "done")
	for i := 0; i < tasksAwake; i++ {
		other := send(t, a, tt, "another")
		other.snap.State = harness.Waiting // also at rest when cleanup runs
	}
	a.talkToTask(first.id)
	a.tasksUI.draft = "more"
	finish := holdTaskPosts(a)
	a.sendTask()
	a.sleepTasks()
	finish()
	if slices.Contains((*runs)[0].did, "close") {
		t.Fatal("idle cleanup closed the pending turn")
	}
}

func TestTasksCancelDuringSetupLookup(t *testing.T) {
	a, r := newFirstRunApp(t)
	old := installHarness
	defer func() { installHarness = old }()
	attempted := make(chan struct{}, 1)
	installHarness = func(context.Context, string, string, func(int64, int64)) error {
		attempted <- struct{}{}
		return harness.ErrDownload
	}
	ready, release := make(chan struct{}, 1), make(chan struct{})
	a.findHarness = func() (string, error) {
		ready <- struct{}{}
		<-release
		return "", harness.ErrNotInstalled
	}
	a.fixTask("", taskFixSetup)
	<-ready
	a.fixTask("", taskFixCancelSetup)
	close(release)
	r.drain(func() bool { return !a.tasks.setup.busy })
	if len(attempted) != 0 {
		t.Fatal("installation started after cancellation")
	}
}

func TestTasksStopAnotherKeepsFollowUp(t *testing.T) {
	a, tt, runs := newTasksApp(t)
	first := send(t, a, tt, "first")
	other := send(t, a, tt, "second")
	a.talkToTask(first.id)
	a.tasksUI.draft = "keep going"
	finish := holdTaskPosts(a)
	a.sendTask()
	a.stopTask(other.id)
	finish()
	if got := (*runs)[0].said; len(got) != 2 || got[1].words != "keep going" || len((*runs)[1].said) != 1 {
		t.Fatal("stopping a different task changed the pending send")
	}
}

func TestTasksTypedFollowUpKeepsTarget(t *testing.T) {
	a, tt, _ := newTasksApp(t)
	a.taskSpoken("rewrite this", "text", panelNotes, "original-field", "")
	item := send(t, a, tt, a.tasksUI.draft)
	answer(a, item, "New text")
	a.talkToTask(item.id)
	a.tasksUI.draft = "shorter"
	a.sendTask()
	answer(a, item, "Short")
	if !a.canInsertTask(item) || item.field != "original-field" {
		t.Fatal("typed follow-up lost the original field")
	}
}

func TestTasksSendDuringStopStaysDraft(t *testing.T) {
	a, tt, runs := newTasksApp(t)
	item := send(t, a, tt, "first")
	a.talkToTask(item.id)
	a.tasksUI.draft = "later"
	change(a, item, func(s *harness.Snapshot) { s.State = harness.Stopping })
	if a.tasksPageModel(a.now()).Ready {
		t.Fatal("send enabled while the task is stopping")
	}
	finish := holdTaskPosts(a)
	a.sendTask()
	change(a, item, func(s *harness.Snapshot) { s.State = harness.Stopped })
	finish()
	if len((*runs)[0].said) != 1 || a.tasksUI.draft != "later" || a.tasks.sending {
		t.Fatal("sending during stop automatically resumed the task")
	}
}
