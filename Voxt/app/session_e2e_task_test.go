package main

import (
	"strings"
	"testing"
	"time"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/harness"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/helpertest"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
	"github.com/sgl-project/sglang-omni/Voxt/internal/hotkey"
	"github.com/sgl-project/sglang-omni/Voxt/internal/overlay/layout"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

// TestSessionTask: the task shortcut, speech, the shortcut: the text
// waits in the card with the text that was selected, and nothing is
// sent or inserted. Once the task ended, Insert pastes its answer into the
// app it was spoken in.
func TestSessionTask(t *testing.T) {
	_, keys, _ := fileSetup(t, "tidy the folder", &fakeChat{text: "Tidy the folder."})
	ev := script(t, hotkeyLine(0, hotkey.Task, proto.PhaseTrigger))
	a := newSessionApp(t, helpertest.Opt("selection", "buy milk")+","+ev, func(s *settings.Settings) {
		s.Audio.Sounds = false
		s.Features.Task = settings.Hotkey{Keys: "RightShift", Trigger: settings.TriggerTap}
		s.Features.TasksOn, s.Features.TaskTold = true, true
	}, keys)
	a.pump("the recording", func() bool { return a.sess.State == session.Recording })
	if v := a.taskPanelModel(time.Now()); !a.panelVisible() || !v.Drafting || v.Card != nil || v.Draft.Voice == nil || !v.Draft.Voice.Recording || v.Draft.Ready || a.panel.keyed || a.overlayModeNow() != ovHidden || a.pillModeNow(ovHidden) != ovHidden {
		t.Fatal("the first task must record in its editor without taking the source app's keyboard")
	}
	a.speak()
	if !strings.Contains(a.hotkeysSent, `"id":"finish"`) {
		t.Fatal("Return not bound during task recording")
	}
	a.hotkeyFired(proto.HotkeyEventParams{Binding: hotkey.FinishID, Phase: proto.PhaseTrigger, Behavior: proto.BehaviorTap})
	a.pump("the end", func() bool { return a.sess.State.Ended() })
	if end := a.sess; end.State != session.Done || !end.Task || end.Inserted || end.Card {
		t.Fatalf("end %+v", end)
	}
	a.pump("the draft", func() bool { return a.tasksUI.draft != "" })
	// The draft shows in the task panel, with the keyboard: the main window stays where it was.
	if a.tasksUI.draft != "Tidy the folder." || a.shownPath() == tasksPath || !a.panel.draft || !a.panel.keyed || len(a.tasks.items) != 0 {
		t.Errorf("draft %q on %s, panel %+v, %d tasks", a.tasksUI.draft, a.shownPath(), a.panel, len(a.tasks.items))
	}
	if p := a.pasted(); len(p) != 0 {
		t.Errorf("pasted %+v", p)
	}
	target := a.sess.Target
	if a.tasks.selection.Text != "buy milk" || a.tasks.target != target || target.PID == 0 {
		t.Fatalf("selection %q, target %+v of the session's %+v", a.tasks.selection.Text, a.tasks.target, target)
	}

	// The user sends it: the selection goes along as context.
	runs := fakeTasks(t, a.app)
	a.sendTask()
	a.pump("the task", func() bool { return len(a.tasks.items) == 1 })
	task := (*runs)[0]
	if len(*runs) != 1 || len(task.said) != 1 || task.said[0].words != "Tidy the folder." || !strings.Contains(task.said[0].context, "buy milk") {
		t.Errorf("sent %+v", task.said)
	}
	// The selected card keeps the keyboard so Escape can close it.
	if item := a.tasks.items[0]; a.panel.draft || !a.panel.keyed || !a.panel.open || a.panel.current != item.id {
		t.Errorf("after Send: panel %+v", a.panel)
	}
	// Insert directly from the result without reopening the card.
	task.mu.Lock()
	task.snap.State, task.snap.Result = harness.Waiting, "Here it is:\n```\nops[op](a, b)\n```"
	task.mu.Unlock()
	task.changes <- struct{}{}
	a.pump("the answer", func() bool { return a.tasks.items[0].snap.State == harness.Waiting })
	if a.notice != nil || !a.panel.open || !a.panelVisible() || a.panel.current != a.tasks.items[0].id {
		t.Errorf("the end: notice %+v, panel %+v", a.notice, a.panel)
	}
	a.insertTaskAnswer(a.tasks.items[0].id)
	a.pump("the paste", func() bool { return len(a.pasted()) > 0 })
	if p := a.pasted(); len(p) != 1 || p[0].Text != "ops[op](a, b)" || p[0].TargetPID != target.PID || p[0].TaskField != "test-field" {
		t.Errorf("pasted %+v", p)
	}
}

// A task stays on its card while another editor has focus. Back in
// the original app, two clicks during one insert produce one paste.
func TestTaskInsertAfterSwitch(t *testing.T) {
	target := helpertest.Apps["com.tinyspeck.slackmacgap"]
	other := helpertest.Apps["com.apple.TextEdit"]
	ev := script(t, activatedLine(0, other.BundleID), activatedLine(1500, target.BundleID))
	a := newSessionApp(t, ev, func(s *settings.Settings) { s.Audio.Sounds = false; s.Features.TasksOn = true }, nil)
	item := &taskItem{id: "t1", target: target, field: "test-field", snap: harness.Snapshot{State: harness.Waiting, Result: "Hello"}}
	a.tasks.items = []*taskItem{item}
	a.panel.draft = true
	a.panelSaid(item)

	a.pump("another editor", func() bool { return a.front.PID == other.PID })
	a.insertTaskAnswer(item.id)
	a.pump("the refusal", func() bool { return !item.inserting })
	if p := a.pasted(); len(p) != 0 || a.panel.current != item.id || a.notice == nil {
		t.Fatalf("switched away: pasted %+v, card %q, notice %+v", p, a.panel.current, a.notice)
	}

	a.pump("the original app", func() bool { return a.front.PID == target.PID })
	a.insertTaskAnswer(item.id)
	a.insertTaskAnswer(item.id)
	a.pump("the insert", func() bool { return !item.inserting })
	a.insertTaskAnswer(item.id)
	a.pump("the repeated click", func() bool { return !item.inserting })
	if p := a.pasted(); len(p) != 1 || p[0].Text != "Hello" || p[0].TargetPID != target.PID || !p[0].TargetOnly || a.panel.current == item.id {
		t.Fatalf("back in the original app: pasted %+v, card %q", p, a.panel.current)
	}
}

// Drive the actual card controls and session manager, with fake audio and ASR.
func TestTaskCardVoice(t *testing.T) {
	_, keys, _ := fileSetup(t, "more detail", &fakeChat{text: "More detail."})
	a := newSessionApp(t, helpertest.Opt("selection", "unrelated text"), func(s *settings.Settings) {
		s.Audio.Sounds = false
		s.Features.Task = settings.Hotkey{Keys: "RightShift", Trigger: settings.TriggerTap}
		s.Features.TasksOn, s.Features.TaskTold = true, true
	}, keys)
	runs := fakeTasks(t, a.app)
	a.taskSpoken("write a plan", "", panelNotes, "original", "")
	a.sendTask()
	a.pump("the task", func() bool { return len(a.tasks.items) == 1 && !a.tasks.sending })
	item := a.tasks.items[0]
	tt := hudTester(func(c *ui.Context) {
		state := a.taskPanelModel(time.Now())
		taskPanelView(c, &state, a.app, &a.tasksUI, a.taskPanelLook())
	}, panelCardW+2*layout.Pad, panelCardH+2*layout.Pad)
	tt.SetFocused(true)
	checkCard := func() {
		t.Helper()
		if !a.panelVisible() || !a.panel.draft || a.panel.current != item.id || a.overlayModeNow() != ovHidden || a.pillModeNow(ovHidden) != ovHidden {
			t.Fatalf("lost the task card in %s (%+v): %v, %v, %v", a.sess.State, a.sess.Problem, a.panelVisible(), a.overlayModeNow(), a.pillModeNow(ovHidden))
		}
	}
	click(t, tt, a.taskPanelModel(time.Now()).Capsule.Text)
	click(t, tt, "Record")
	a.pump("one-click recording", func() bool { return a.sess.State == session.Recording })
	checkCard()
	a.tasksUI.draft = "first line"
	click(t, tt, "Cancel")
	a.pump("cancel", func() bool { return a.sess.State == session.Cancelled })
	if a.tasksUI.draft != "first line" || !a.panelVisible() {
		t.Fatal("cancel lost the draft")
	}
	tap(a, hotkey.Task, panelNotes)
	a.pump("shortcut recording", func() bool { return a.sess.State == session.Recording })
	checkCard()
	click(t, tt, "Cancel")
	a.pump("cancel shortcut recording", func() bool { return a.sess.State == session.Cancelled })
	frames(tt)
	if err := tt.ClickControl("Record"); err != nil {
		t.Fatal(err)
	}
	a.pump("card recording", func() bool { return a.sess.State == session.Recording })
	a.speak()
	checkCard()
	frames(tt)
	if _, ok := tt.Find("Input level"); !ok {
		t.Fatal("missing waveform")
	}
	if err := tt.ClickControl("Stop recording"); err != nil {
		t.Fatal(err)
	}
	a.pump("recognition", func() bool { return a.sess.State == session.Recognizing })
	checkCard()
	if !hasExact(tt, "Transcribing…") || a.taskPanelModel(time.Now()).Draft.Ready {
		t.Fatal("expected recognition to keep the draft pending")
	}
	a.pump("draft", func() bool { return a.sess.State.Ended() })
	if a.tasks.to != item.id || a.tasksUI.draft != "first line\nMore detail." || a.tasks.selection.Text != "" || len((*runs)[0].said) != 1 || a.tasks.sending {
		t.Fatalf("draft %q on %q, selection %q, sent %d", a.tasksUI.draft, a.tasks.to, a.tasks.selection.Text, len((*runs)[0].said))
	}
	frames(tt)
	tt.Key(0, ui.KeyEnter)
	frames(tt)
	a.pump("follow-up", func() bool { return !a.tasks.sending })
	if !a.panel.open || a.panel.current != item.id || !a.panelVisible() {
		t.Fatal("manual voice follow-up lost its card")
	}
	if len(*runs) != 1 || len((*runs)[0].said) != 2 || item.target != panelNotes || item.field != "original" {
		t.Fatal("wrong conversation or insertion target")
	}
}
