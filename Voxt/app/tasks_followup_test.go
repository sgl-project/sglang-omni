package main

import (
	"testing"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/harness"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
)

func holdTaskPosts(a *app) func() {
	var posted []func()
	a.postQueue = func(f func()) { posted = append(posted, f) }
	return func() {
		a.postQueue = nil
		for _, f := range posted {
			f()
		}
	}
}

func TestTaskFollowUpRouting(t *testing.T) {
	for _, timing := range []string{"afterStart", "beforeStart", "recordBeforeEndAfter", "explicitNew", "anotherRunning"} {
		t.Run(timing, func(t *testing.T) {
			r := newPanelRig(t)
			a := r.a
			var other *taskItem
			if timing == "anotherRunning" {
				other = r.begin("archive the old report")
			}
			r.speak("rewrite the minutes")
			a.talkToTask("")
			finish := holdTaskPosts(a)
			r.key(0, ui.KeyEnter)
			if !a.tasks.sending {
				t.Fatal("first not in flight")
			}
			if timing == "afterStart" || timing == "explicitNew" {
				finish()
			}
			a.taskKeyPressed()
			if timing == "recordBeforeEndAfter" {
				finish()
			}
			a.sessionEnded(session.Snapshot{ID: "next", State: session.Done, Task: true, Result: "make it shorter", Target: panelNotes, TaskField: "test-field"})
			if timing == "beforeStart" || timing == "anotherRunning" {
				if d := r.view().Draft; d.To != "" || !d.Sending || d.Ready {
					t.Fatal("draft hidden or enabled while starting")
				}
				finish()
			}
			frames(r.tt)
			if a.tasksUI.draft != "make it shorter" || len(a.tasks.items) == 0 {
				t.Fatalf("draft %q", a.tasksUI.draft)
			}
			first := a.tasks.items[0]
			if first == other || !first.snap.State.Busy() {
				t.Fatal("newest task not busy")
			}
			if timing == "explicitNew" {
				a.talkToTask("")
			}
			same := a.tasks.to == first.id
			wrong := other != nil && a.tasks.to == other.id
			r.key(0, ui.KeyEnter)
			sent := first.run.(*fakeTask).said
			t.Logf("intended=%v, older=%v, tasks=%d, turns=%d", same, wrong, len(a.tasks.items), len(sent))
			if timing == "explicitNew" {
				if len(a.tasks.items) != 2 || len(sent) != 1 {
					t.Fatal("new did not split")
				}
				return
			}
			if len(sent) != 2 || sent[1].words != "make it shorter" {
				t.Error("follow-up not delivered to the task just sent")
			}
		})
	}
}

func TestTaskFollowUpChooseTarget(t *testing.T) {
	for _, choice := range []string{"selectOlder", "selectOlderAfterSpeech", "selectNewBeforeStart", "selectNewAfterStart", "keepDraftOnEsc"} {
		t.Run(choice, func(t *testing.T) {
			r := newPanelRig(t)
			a := r.a
			other := r.begin("archive the old report")
			r.speak("rewrite the minutes")
			a.talkToTask("")
			finish := holdTaskPosts(a)
			r.key(0, ui.KeyEnter)
			if choice == "selectOlder" {
				a.panelShowTask(other.id)
			}
			r.speak("make it shorter")
			if choice == "selectOlderAfterSpeech" {
				a.talkToTask(other.id)
			}
			if choice == "selectNewBeforeStart" {
				a.talkToTask("")
			}
			if choice == "keepDraftOnEsc" {
				r.key(0, ui.KeyEscape)
			}
			finish()
			frames(r.tt)
			first := a.tasks.items[0]
			if len(first.run.(*fakeTask).said) != 1 || len(other.run.(*fakeTask).said) != 1 || a.tasksUI.draft != "make it shorter" {
				t.Fatalf("lost or sent without confirmation")
			}
			if choice == "selectNewAfterStart" {
				click(t, r.tt, "Make it a new task")
			}
			if choice == "keepDraftOnEsc" {
				if a.tasks.to != first.id || !a.tasksPageModel(r.clock).Ready {
					t.Fatal("kept draft lost destination")
				}
				a.sendTask()
			} else {
				r.key(0, ui.KeyEnter)
			}
			dest := a.tasks.items[0]
			switch choice {
			case "selectOlder", "selectOlderAfterSpeech":
				if dest != other {
					t.Fatal("didn't respect switching to older task")
				}
			case "selectNewAfterStart", "selectNewBeforeStart":
				if len(a.tasks.items) != 3 || dest == first || dest == other {
					t.Fatal("didn't respect explicit new")
				}
			case "keepDraftOnEsc":
				if dest != first {
					t.Fatal("kept draft sent to another task")
				}
			}
			sent := dest.run.(*fakeTask).said
			if got := sent[len(sent)-1].words; got != "make it shorter" {
				t.Fatalf("sent %q", got)
			}
		})
	}
}
func TestTaskFollowUpFailedFirst(t *testing.T) {
	for _, timing := range []string{"beforeFailure", "afterFailure", "retryAfterSwitch"} {
		t.Run(timing, func(t *testing.T) {
			r := newPanelRig(t)
			a := r.a
			old := r.begin("archive the old report")
			r.speak("rewrite the minutes")
			a.talkToTask("")
			find := a.findHarness
			a.findHarness = func() (string, error) { return "", harness.ErrNotInstalled }
			finish := holdTaskPosts(a)
			r.key(0, ui.KeyEnter)
			a.taskKeyPressed()
			if timing == "afterFailure" {
				finish()
			}
			a.sessionEnded(session.Snapshot{ID: "next", State: session.Done, Task: true, Result: "make it shorter", Target: panelNotes, TaskField: "test-field"})
			if timing == "retryAfterSwitch" {
				a.talkToTask(old.id)
			}
			if timing != "afterFailure" {
				finish()
			}
			frames(r.tt)
			if a.tasks.selection.Text != "the selected words" || a.tasks.to != "" || a.tasksUI.draft != "rewrite the minutes\nmake it shorter" || len(a.tasks.items) != 1 || len(old.run.(*fakeTask).said) != 1 {
				t.Fatalf("failed delivery redirected draft=%q to %q", a.tasksUI.draft, a.tasks.to)
			}
			a.findHarness = find
			a.tasksShown()
			frames(r.tt)
			r.key(0, ui.KeyEnter)
			if len(a.tasks.items) != 2 || len(old.run.(*fakeTask).said) != 1 || a.tasks.items[0].run.(*fakeTask).said[0].words != "rewrite the minutes\nmake it shorter" {
				t.Fatal("retry failed or reached old task")
			}
		})
	}
}
