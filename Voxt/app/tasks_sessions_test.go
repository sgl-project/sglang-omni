package main

import (
	"strconv"
	"testing"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/harness"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

func TestTaskSessionRoundTrip(t *testing.T) {
	r := newPanelRig(t)
	a := r.a
	a.setSessionsOn(true)
	a.boxIn(panelNotes)
	a.box.text = "leave this unsent"
	a.taskKeyPressed()
	a.panelListen()
	a.sess = session.Snapshot{ID: "voice", Kind: store.KindTranscribe, Task: true, State: session.Recording}
	a.sess.Partial = "early text"
	v := r.view()
	if v.Draft.LiveText != "early text" || a.tasksUI.draft != "" {
		t.Fatal("partial speech must stay out of the draft")
	}
	a.prefs.Overlay.HideLiveText = true
	if r.view().Draft.LiveText != "" {
		t.Fatal("ignored the live text preference")
	}
	a.prefs.Overlay.HideLiveText = false
	if !a.taskVoiceOnCard() || !a.panelVisible() || len(v.Sessions) != 2 || !v.Sessions[1].Task || !v.Sessions[1].Current {
		t.Fatalf("task recording: %+v", v.Sessions)
	}
	a.showSession(a.slot)
	a.newSession()
	if !a.taskInFront() || len(a.sessions()) != 1 {
		t.Fatal("left the task during capture")
	}
	a.sess.State = session.Done
	a.sess.Raw = "private task"
	a.sess.Result = "weekly report"
	a.sessionEnded(a.sess)
	if a.sessions()[0].title != "" {
		t.Fatal("task named the normal conversation")
	}
	frames(r.tt)
	click(t, r.tt, "Session 1")
	if a.panelVisible() || !a.box.open || a.box.text != "leave this unsent" || a.tasksUI.draft != "weekly report" {
		t.Fatal("lost either draft on return to Rewrite")
	}
	chips := a.boxViewState().Sessions
	if len(chips) != 2 || !chips[0].Current || chips[1].Current || !chips[1].Task {
		t.Fatalf("rewrite chips %+v", chips)
	}
	a.sessionShortcut(0, true)
	if !a.panelVisible() || !a.panel.draft || a.tasksUI.draft != "weekly report" {
		t.Fatal("lost the new task")
	}
	a.sendTask()
	item := a.tasks.items[0]
	a.switchSession(a.slot)
	answer(a, item, "ready")
	if a.panelVisible() || a.box.text != "leave this unsent" {
		t.Fatal("background result replaced Rewrite")
	}
	a.switchTaskSession(item.id)
	if v := r.view(); v.Card == nil || v.Card.ID != item.id || v.Card.Give != "ready" || !a.panelVisible() {
		t.Fatalf("return to task: %+v", v.Card)
	}
	a.sgliveStopped(sgliveTroubleOf(errSGLiveWasOpen))
	if notice := a.ov.projection.view.Notice; !a.ov.shown || notice == nil || notice.Action != actionSGLiveAgain || !a.panelVisible() {
		t.Fatal("the hidden Rewrite draft swallowed the SGLive restart notice on the task")
	}
	a.panelFold()
	setTasksOn(a, false)
	if chips := a.boxViewState().Sessions; len(chips) != 1 || chips[0].Task || !chips[0].Current {
		t.Fatalf("unexpected chips with tasks disabled: %+v", chips)
	}
	if a.taskInFront() || !a.box.open || a.box.text != "leave this unsent" {
		t.Fatal("fold abandoned previous session")
	}
}

func TestTaskSessionsIsolateEditors(t *testing.T) {
	r := newPanelRig(t)
	a := r.a
	a.setSessionsOn(true)
	first := r.begin("report")
	second := r.begin("summary")
	a.switchTaskSession(first.id)
	a.talkToTask(first.id)
	a.taskSpoken("one line", "private selection", panelNotes, "original", first.id)
	a.switchTaskSession(second.id)
	if a.tasksUI.draft != "" || a.tasks.selection.Text != "" || a.tasks.field != "" || a.taskListening() != second.id {
		t.Fatal("the first editor followed us")
	}
	r.change(first, func(s *harness.Snapshot) { s.State = harness.Waiting; s.Result = "done" })
	if a.panel.current != second.id {
		t.Fatal("background completion took over")
	}
	a.switchTaskSession(first.id)
	if a.tasksUI.draft != "one line" || a.tasks.selection.Text != "private selection" || a.tasks.field != "original" || a.tasks.to != first.id || !a.panel.draft {
		t.Fatal("didn't restore the original draft and target")
	}
	a.talkToTask("")
	if a.taskListening() != "" {
		t.Fatal("a new task followed the newest busy one")
	}
	draft := a.currentTaskDraft()
	a.switchTaskSession(second.id)
	if a.panel.current != second.id || a.currentTaskDraft() != (waitingTaskDraft{}) || a.tasks.newDraft == nil {
		t.Fatal("new draft blocked or followed the switch")
	}
	a.switchTaskSession("")
	if a.currentTaskDraft() != draft || a.tasks.newDraft != nil || a.tasksUI.draft != "one line" || a.tasks.to != "" {
		t.Fatal("moved an unsent new task to another conversation")
	}
	a.setSessionsOn(false)
	if len(r.view().Sessions) != 0 || !a.panelVisible() {
		t.Fatal("task must still work without the session strip")
	}
}

func TestTaskClearedSpeechSwitch(t *testing.T) {
	r := newPanelRig(t)
	a := r.a
	a.setSessionsOn(true)
	first := r.begin("first")
	second := r.begin("second")
	a.talkToTask("")
	a.taskSpoken("discard", "private", panelNotes, "field", "")
	a.tasksUI.draft = "  "
	a.sessionShortcut(len(a.sessions()), false)
	if a.panel.current != first.id || a.currentTaskDraft() != (waitingTaskDraft{}) {
		t.Fatal("cleared new task blocked the numbered shortcut or retained context")
	}
	r.speak("also discard")
	r.key(ui.Cmd, ui.KeyA)
	r.key(0, ui.KeyBackspace)
	if a.currentTaskDraft() != (waitingTaskDraft{}) {
		t.Fatal("deleting all the words kept the selection or insertion target")
	}
	a.sessionShortcut(len(a.sessions())+1, false)
	if a.panel.current != second.id || first.waitingDraft != nil || a.currentTaskDraft() != (waitingTaskDraft{}) {
		t.Fatal("cleared follow-up became a parked draft")
	}
}

func TestTaskTabsKeepDraft(t *testing.T) {
	r := newPanelRig(t)
	a := r.a
	a.setSessionsOn(false)
	first := r.begin("first")
	second := r.begin("second")
	a.talkToTask(first.id)
	r.speak("only for first")
	draft := a.currentTaskDraft()
	click(t, r.tt, "second")
	a.taskKeyPressed()
	if a.tasks.heardFor != second.id || a.currentTaskDraft() != (waitingTaskDraft{}) {
		t.Fatal("tab still targets the previous task")
	}
	frames(r.tt)
	click(t, r.tt, "first")
	if a.tasks.to != first.id || !a.panel.draft || a.currentTaskDraft() != draft {
		t.Fatal("switching back lost the draft")
	}
}

func TestTaskTabNumbers(t *testing.T) {
	r := newPanelRig(t)
	a := r.a
	a.setSessionsOn(false)
	first := r.begin("alpha")
	a.panelShowTask(first.id)
	if !hasExact(r.tt, "alpha") || hasExact(r.tt, "1 Task") || hasExact(r.tt, "1 alpha") {
		t.Fatalf("single task title: %v", r.tt.Texts())
	}
	second := r.begin("beta")
	a.panelShowTask(second.id)
	if !hasExact(r.tt, "1 alpha") || !hasExact(r.tt, "2 beta") {
		t.Fatalf("task numbers: %v", r.tt.Texts())
	}
	a.setSessionsOn(true)
	if !hasExact(r.tt, "1 New session") || !hasExact(r.tt, "2 alpha") || !hasExact(r.tt, "3 beta") {
		t.Fatalf("session numbers: %v", r.tt.Texts())
	}
	a.sessionShortcut(1, false)
	if a.panel.current != first.id {
		t.Fatal("shortcut 2 missed the second visible tab")
	}
}

// Folding drops the horizontal scroller. The same task must be visible when it comes back.
func TestTaskPanelReopensOnCurrentTab(t *testing.T) {
	for _, sessions := range []bool{false, true} {
		t.Run("sessions="+strconv.FormatBool(sessions), func(t *testing.T) {
			r := newPanelRig(t)
			r.a.setSessionsOn(sessions)
			for _, word := range []string{"First", "Second", "Third", "Fourth"} {
				item := r.begin(word + " long task for the meeting")
				r.a.panelShowTask(item.id)
				frames(r.tt)
			}
			state := r.view()
			label := state.Tabs[len(state.Tabs)-1].Text
			if sessions {
				label = "Session " + strconv.Itoa(len(state.Sessions))
			}
			check := func(when string) {
				t.Helper()
				row, ok := r.tt.Find("Sessions")
				tab, found := r.tt.Find(label)
				if !ok || !found || tab.W <= 0 || tab.X < row.X-1 || tab.X+tab.W > row.X+row.W+1 {
					t.Fatalf("%s: %q at %+v outside the tab strip %+v", when, label, tab, row)
				}
			}
			check("before folding")
			r.a.panelFold()
			frames(r.tt)
			r.a.reopenTaskPanel()
			frames(r.tt)
			if r.view().Card.ID != state.Card.ID {
				t.Fatal("reopened a different task")
			}
			check("after reopening")
		})
	}
}

func TestTaskNewDraftTabRoundTrip(t *testing.T) {
	for _, sessions := range []bool{true, false} {
		r := newPanelRig(t)
		a := r.a
		a.setSessionsOn(sessions)
		first := r.begin("old task")
		a.newPanelTask()
		a.tasksUI.draft = "private new draft"
		a.tasks.selection.Text = "selected text"
		draft := a.currentTaskDraft()
		a.panelShowTask(first.id)
		if a.panel.current != first.id || a.currentTaskDraft() != (waitingTaskDraft{}) {
			t.Fatal("new draft crossed into history")
		}
		a.talkToTask(first.id)
		a.tasksUI.draft = "only for old task"
		frames(r.tt)
		label := "2 New task"
		if sessions {
			label = "3 New task"
		}
		click(t, r.tt, label)
		if a.panel.current != "" || a.tasks.to != "" || a.currentTaskDraft() != draft {
			t.Fatal("missing new draft")
		}
		a.panelShowTask(first.id)
		if a.tasks.to != first.id || a.tasksUI.draft != "only for old task" || a.tasks.selection.Text != "" {
			t.Fatal("follow-up lost or mixed with new draft")
		}
	}
}
