package main

import (
	"testing"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/harness"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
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
	a.panelFold()
	setTasksOn(a, false)
	if chips := a.boxViewState().Sessions; len(chips) != 1 || chips[0].Task || !chips[0].Current {
		t.Fatalf("unexpected chips with tasks disabled: %+v", chips)
	}
	if a.taskInFront() || !a.box.open || a.box.text != "leave this unsent" {
		t.Fatal("fold abandoned previous session")
	}
}

// TestSessionSwitchKeepsTheCardSize: with sessions on, the session row
// switches between the Rewrite card and the task card, so both have one
// size, by default and after a resize of either. The task card had its own
// (462×380, 196 for a new task) beside Rewrite's 440×460, and the window
// jumped on every switch. A size saved for the task card alone stays in the
// settings and is the task card's again with sessions off.
func TestSessionSwitchKeepsTheCardSize(t *testing.T) {
	r := newPanelRig(t)
	a := r.a
	a.setSessionsOn(true)
	own := settings.CardFrame{W: 500, H: 400}
	a.updateSettings(func(s *settings.Settings) { s.Features.CardFrames = map[string]settings.CardFrame{"task": own} })
	a.boxIn(panelNotes)
	a.box.area, a.panel.win.area = ovTestArea, ovTestArea
	same := func(when string) {
		t.Helper()
		boxW, boxH := a.boxFace()
		if w, h := a.panelFace(); w != boxW || h != boxH {
			t.Fatalf("%s: the task card %d×%d, the Rewrite card %d×%d", when, w, h, boxW, boxH)
		}
	}
	r.speak("report")
	if !a.panel.open || a.panel.current != "" {
		t.Fatalf("no new task's draft: open %v, current %q", a.panel.open, a.panel.current)
	}
	same("a new task")
	a.talkToTask("")
	r.key(0, ui.KeyEnter)
	if len(a.tasks.items) != 1 {
		t.Fatalf("the task was not sent: %+v", a.tasks.problem)
	}
	item := a.tasks.items[0]
	a.switchTaskSession(item.id)
	if !a.panel.open || a.panel.current != item.id {
		t.Fatalf("the task's card is not open: open %v, current %q", a.panel.open, a.panel.current)
	}
	same("a task")
	w, h := a.panelFace()
	a.resizeTaskCard(cardEdgeRight|cardEdgeBottom, 80, 40)
	a.endTaskResize()
	a.switchSession(a.slot)
	// The Ask card is as high as its content: only the width carries over.
	if boxW, _ := a.boxFace(); boxW != w+80 {
		t.Fatalf("after the task card grew by 80 from %d wide: the Ask card is %d wide", w, boxW)
	}
	a.switchTaskSession(item.id)
	if pw, ph := a.panelFace(); pw != w+80 || ph != h+40 {
		t.Fatalf("the resized task card %d×%d, want %d×%d", pw, ph, w+80, h+40)
	}
	if got := a.prefs.Features.CardFrames["task"]; got != own {
		t.Fatalf("the task card's own saved size %v, want %v", got, own)
	}
	a.setSessionsOn(false)
	if w, h := a.panelFace(); w != own.W || h != own.H {
		t.Fatalf("with sessions off: the task card %d×%d, want its own %v", w, h, own)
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
	a.switchTaskSession(second.id)
	if a.tasksUI.draft != "one line" || a.tasks.to != "" {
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
