package main

import (
	"os"
	"strings"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
)

func TestTaskLateSpeech(t *testing.T) {
	for _, tc := range []string{"otherFinishes", "firstFinishes", "chooseB", "typeInB", "firstFinishesWithDraftInB", "sameTaskDraft"} {
		t.Run(tc, func(t *testing.T) {
			r := newPanelRig(t)
			a := r.a
			first := r.begin("task A")
			other := r.begin("task B")
			a.panelShowTask(first.id)
			a.taskKeyPressed()
			if a.tasks.heardFor != first.id {
				t.Fatal("did not start with A")
			}
			a.sess = session.Snapshot{ID: "late-A", Task: true, State: session.Recognizing}
			switch tc {
			case "otherFinishes":
				answer(a, other, "done B")
			case "firstFinishes":
				answer(a, first, "done A")
			case "sameTaskDraft":
				a.talkToTask(first.id)
				a.tasksUI.draft = "typed A"
			default:
				// Switch to another task on the Tasks page while recognition is pending.
				a.front = proto.App{PID: os.Getpid()}
				a.navigate(tasksPath)
				a.talkToTask(other.id)
				if tc != "chooseB" {
					a.tasksUI.draft = "typed B"
					a.tasks.selection = taskSelection{Text: "context B", App: "Mail"}
					a.tasks.target = proto.App{PID: 78, Name: "Mail"}
					a.tasks.field = "field-B"
					a.tasks.spoken = true
				}
				if tc == "firstFinishesWithDraftInB" {
					answer(a, first, "done A")
				}
			}
			a.sess = session.Snapshot{ID: "late-A", Task: true, State: session.Done, Result: "words A", Selection: "context A", Target: panelNotes, TaskField: "field-A"}
			a.sessionEnded(a.sess)
			left, right := (*r.runs)[0], (*r.runs)[1]
			if len(left.said) != 1 || len(right.said) != 1 {
				t.Fatal("sent without confirmation")
			}
			t.Logf("draft on A=%t B=%t text=%q selection=%q field=%q", a.tasks.to == first.id, a.tasks.to == other.id, a.tasksUI.draft, a.tasks.selection.Text, a.tasks.field)
			switch tc {
			case "chooseB", "typeInB", "firstFinishesWithDraftInB":
				if tc != "chooseB" && (a.tasks.to != other.id || a.tasksUI.draft != "typed B" || a.tasks.selection.Text != "context B" || a.tasks.field != "field-B" || a.tasks.target.PID != 78) {
					t.Error("changed B's unfinished draft or its context")
				}
				if a.tasks.to == other.id {
					a.sendTask()
					if len(right.said) > 1 {
						t.Logf("confirmed B got %+v", right.said[1])
						if strings.Contains(right.said[1].words, "words A") || strings.Contains(right.said[1].context, "context A") {
							t.Error("A's speech or selection was sent to B")
						}
					}
					a.talkToTask(first.id)
				}
			}
			want := "words A"
			if tc == "sameTaskDraft" {
				want = "typed A\nwords A"
			}
			if a.tasks.to != first.id || a.tasksUI.draft != want || a.tasks.selection.Text != "context A" || a.tasks.field != "field-A" {
				t.Fatal("A's draft was lost or redirected")
			}
			a.sendTask()
			if len(*r.runs) != 2 || len(left.said) != 2 || left.said[1].words != want || !strings.Contains(left.said[1].context, "context A") {
				t.Fatal("A did not receive its own follow-up exactly once")
			}
		})
	}
}

func TestTaskReviewLateDraft(t *testing.T) {
	a, tt, runs := newTasksApp(t)
	first := send(t, a, tt, "task A")
	other := send(t, a, tt, "task B")
	a.front = proto.App{PID: os.Getpid()}
	a.talkToTask(first.id)
	a.taskSpoken("typed A", "context A", panelNotes, "field-A", first.id)
	frames(tt)
	a.talkToTask(other.id)
	if a.tasks.to != other.id || a.tasksUI.draft != "" || a.tasks.selection.Text != "" || a.tasks.field != "" {
		t.Fatal("switching to an empty draft carried A's words or selection to B")
	}
	frames(tt)
	a.talkToTask(first.id)
	if a.tasks.to != first.id || a.tasksUI.draft != "typed A" || a.tasks.selection.Text != "context A" || a.tasks.field != "field-A" {
		t.Fatal("lost A's draft or insertion target")
	}
	a.taskKeyPressed()
	if a.tasks.heardFor != first.id {
		t.Fatal("did not listen to the selected task")
	}
	a.sess = session.Snapshot{ID: "late-A", Task: true, State: session.Recognizing}
	frames(tt)
	a.talkToTask(other.id)
	if a.tasks.to != other.id || a.tasksUI.draft != "" {
		t.Fatal("words from A followed the switch to B")
	}
	a.tasksUI.draft = "typed B"
	a.tasks.selection = taskSelection{Text: "context B", App: "Mail"}
	a.tasks.target = proto.App{PID: 78, Name: "Mail"}
	a.tasks.field = "field-B"
	a.tasks.spoken = true
	a.sess = session.Snapshot{ID: "late-A", State: session.Done, Task: true, Result: "words A", Selection: "context A", Target: panelNotes, TaskField: "field-A"}
	a.sessionEnded(a.sess)
	frames(tt)
	for range 2 {
		click(t, tt, "task A")
		if a.tasks.to != first.id || a.tasksUI.draft != "typed A\nwords A" || a.tasks.selection.Text != "context A" || a.tasks.field != "field-A" {
			t.Fatal("could not recover A's own words and context")
		}
		frames(tt)
		click(t, tt, "task B")
		if a.tasks.to != other.id || a.tasksUI.draft != "typed B" || a.tasks.selection.Text != "context B" || a.tasks.field != "field-B" || a.tasks.target.PID != 78 {
			t.Fatal("could not recover B's own words and context")
		}
		frames(tt)
	}
	if len(*runs) != 2 || len((*runs)[0].said) != 1 || len((*runs)[1].said) != 1 {
		t.Fatal("switch sent a draft")
	}
	panel := openListedTask(t, a, tt, other)
	click(t, panel, "Send")
	frames(tt)
	tt = openListedTask(t, a, tt, first)
	frames(tt)
	click(t, tt, "Send")
	frames(tt)
	left, right := (*runs)[0].said, (*runs)[1].said
	if len(*runs) != 2 || len(left) != 2 || len(right) != 2 || left[1].words != "typed A\nwords A" || right[1].words != "typed B" || !strings.Contains(left[1].context, "context A") || !strings.Contains(right[1].context, "context B") {
		t.Fatalf("wrong delivery A=%+v B=%+v", left, right)
	}
}

func TestTaskLateNewSpeech(t *testing.T) {
	a, tt, _ := newTasksApp(t)
	item := send(t, a, tt, "existing")
	a.talkToTask(item.id)
	a.tasksUI.draft = "typed follow-up"
	before := a.currentTaskDraft()
	a.taskSpoken("new task", "private selection", panelNotes, "original", "")
	if a.currentTaskDraft() != before || a.tasks.to != item.id {
		t.Fatal("new speech overwrote the follow-up")
	}
	frames(tt)
	click(t, tt, "Review new task")
	if a.tasks.to != "" || a.tasksUI.draft != "new task" || a.tasks.field != "original" || a.tasks.selection.Text != "private selection" || item.waitingDraft == nil || *item.waitingDraft != before {
		t.Fatal("did not keep both drafts")
	}
}

func TestTaskSpeechAfterRemoval(t *testing.T) {
	r := newPanelRig(t)
	a := r.a
	item := r.begin("first")
	answer(a, item, "done")
	a.forgetTask(item)
	a.notice = nil
	a.taskSpoken("discard", "private", panelNotes, "field", item.id)
	if a.notice == nil || !a.notice.warn || a.tasksUI.draft != "" {
		t.Fatal("missing warning for speech after removal")
	}
}

func TestTaskDeleteFollowUp(t *testing.T) {
	a, tt, runs := newTasksApp(t)
	item := send(t, a, tt, "first")
	answer(a, item, "done")
	a.prefs.Features.TaskDir = t.TempDir()
	a.talkToTask(item.id)
	a.taskSpoken("edit this", "private selection", panelNotes, "original", item.id)
	a.tasksUI.draft = "typed follow-up"
	a.notice = nil
	a.removeTask(item.id)
	a.sendTask()
	if a.task(item.id) != nil || len(*runs) != 1 || len(a.tasks.items) != 0 {
		t.Fatal("the deleted task's follow-up ran as a new task")
	}
	if a.tasks.to != "" || a.currentTaskDraft() != (waitingTaskDraft{}) || a.notice == nil || !a.notice.warn {
		t.Fatal("deletion must clear the follow-up and its context with a warning")
	}
	next := send(t, a, tt, "new request")
	if next.dir != a.tasksDir() || next.run.(*fakeTask).said[0].context != "" {
		t.Fatal("the next task inherited the deleted task's destination or selection")
	}
}

func TestTasksClearWithParkedDraft(t *testing.T) {
	a, tt, _ := newTasksApp(t)
	first := send(t, a, tt, "first")
	answer(a, first, "done")
	second := send(t, a, tt, "second")
	answer(a, second, "done")
	a.talkToTask(first.id)
	a.tasksUI.draft = "keep this follow-up"
	a.talkToTask(second.id)
	a.clearHistory()
	a.talkToTask(first.id)
	if a.task(first.id) != first || a.task(second.id) != nil || a.tasksUI.draft != "keep this follow-up" {
		t.Fatal("clearing history lost a parked draft or kept a task without one")
	}
}

func TestTaskLateSpeechDuringNewSend(t *testing.T) {
	a, tt, runs := newTasksApp(t)
	prior := send(t, a, tt, "prior")
	a.talkToTask(prior.id)
	a.taskSpoken("first part", "prior selection", panelNotes, "old", prior.id)
	a.newPanelTask()
	a.tasksUI.draft = "separate request"
	finish := holdTaskPosts(a)
	a.sendTask()
	if !a.tasks.sending || prior.waitingDraft == nil {
		t.Fatal("expected a parked draft and a pending send")
	}
	a.taskSpoken("second part", "", panelNotes, "latest", prior.id)
	finish()
	next := a.tasks.items[0]
	a.talkToTask(next.id)
	a.talkToTask(prior.id)
	const want = "first part\nsecond part"
	if a.tasksUI.draft != want || a.tasks.field != "latest" || a.tasks.selection.Text != "prior selection" {
		t.Fatalf("recovered draft: %+v", a.currentTaskDraft())
	}
	a.sendTask()
	first, second := prior.run.(*fakeTask).said, next.run.(*fakeTask).said
	if len(*runs) != 2 || len(first) != 2 || first[1].words != want || len(second) != 1 || second[0].words != "separate request" {
		t.Fatal("the follow-up must go to its own task exactly once")
	}
}

func TestLateSpeechAfterTabSwitch(t *testing.T) {
	r := newPanelRig(t)
	a := r.a
	first := r.begin("first")
	second := r.begin("second")
	a.panelShowTask(first.id)
	a.taskSpoken("draft", "selection", panelNotes, "draft-field", first.id)
	a.taskKeyPressed()
	a.panel.micSession = "late"
	a.panelShowTask(second.id)
	a.sessionEnded(session.Snapshot{ID: "late", State: session.Done, Task: true, Result: "for first"})
	if a.tasksUI.draft != "" || a.panel.current != second.id {
		t.Fatal("late speech switched tasks")
	}
	a.panelShowTask(first.id)
	if a.tasks.to != first.id || a.tasksUI.draft != "draft\nfor first" || a.tasks.field != "draft-field" || a.tasks.selection.Text != "selection" {
		t.Fatalf("lost draft context: %+v", a.currentTaskDraft())
	}
}
