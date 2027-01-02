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
	ev := helpertest.Opt("front", textEditApp.BundleID)
	a := newSessionApp(t, helpertest.Opt("selection", "buy milk")+","+ev, func(s *settings.Settings) {
		s.Audio.Sounds = false
		s.Features.Task = settings.Hotkey{Keys: "RightShift", Trigger: settings.TriggerTap}
		s.Features.TasksOn, s.Features.TaskTold = true, true
	}, keys)
	tap(a, hotkey.Task, textEditApp)
	a.pump("the recording", func() bool { return a.sess.State == session.Recording })
	if v := a.taskPanelModel(time.Now()); !a.panelVisible() || !v.Quick || v.Width != 508 || !v.Drafting || v.Card != nil || v.Draft.Voice == nil || !v.Draft.Voice.Recording || v.Draft.Ready || a.panel.keyed || a.overlayModeNow() != ovHidden {
		t.Fatal("the first task must record directly in the compact card without taking the source app's keyboard")
	}
	a.speak()
	if !strings.Contains(a.hotkeysSent, `"id":"finish"`) {
		t.Fatal("Return not bound during task recording")
	}
	tap(a, hotkey.Task, textEditApp) // the shortcut again ends the recording and sends nothing
	a.pump("the end", func() bool { return a.sess.State.Ended() })
	if end := a.sess; end.State != session.Done || !end.Task || end.Inserted || end.Card {
		t.Fatalf("end %+v", end)
	}
	a.pump("the draft", func() bool { return a.tasksUI.draft != "" })
	if v := a.taskPanelModel(time.Now()); !v.Quick || !a.panelVisible() || v.Width != 508 {
		t.Fatalf("task preview: quick=%v, visible=%v, width=%d", v.Quick, a.panelVisible(), v.Width)
	}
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
	a.tasks.missing, a.tasks.noKey = false, false
	// The main window can redraw the same draft after the compact editor
	// takes focus. Only the compact editor controls the send shortcut.
	panel := hudTester(func(c *ui.Context) {
		state := a.taskPanelModel(time.Now())
		taskPanelView(c, &state, a.app, &a.tasksUI, a.taskPanelLook())
	}, panelCardW+2*layout.Pad, panelCardH+2*layout.Pad)
	panel.SetFocused(true)
	frames(panel)
	if !a.tasksUI.draftFocused {
		t.Fatal("the preview editor did not take focus")
	}
	page := ui.NewTester(func(c *ui.Context) {
		state := a.tasksPageModel(time.Now())
		if state.InPanel || state.To != "" {
			t.Fatal("expected a main-window editor")
		}
		tasksPage(c, &state, a.app, &a.tasksUI)
	}, windowWidth, 900)
	page.SetFocused(false)
	frames(page)
	if !a.tasksUI.draftFocused {
		t.Fatal("the main window cleared the preview editor focus")
	}
	tap(a, hotkey.Task, proto.App{BundleID: selfBundleID})
	a.pump("the task", func() bool { return len(a.tasks.items) == 1 })
	task := (*runs)[0]
	if len(*runs) != 1 || len(task.said) != 1 || task.said[0].words != "Tidy the folder." || !strings.Contains(task.said[0].context, "buy milk") {
		t.Errorf("sent %+v", task.said)
	}
	// Sending gives the keyboard back while the task runs.
	if item := a.tasks.items[0]; a.panel.draft || a.panel.keyed || a.panel.open || a.panel.current != item.id {
		t.Errorf("after Send: panel %+v", a.panel)
	}
	// Insert from the background result without reopening the card.
	task.mu.Lock()
	task.snap.State, task.snap.Result = harness.Waiting, "Here it is:\n```\nops[op](a, b)\n```"
	task.mu.Unlock()
	task.changes <- struct{}{}
	a.pump("the answer", func() bool { return a.tasks.items[0].snap.State == harness.Waiting })
	if a.panel.open || !a.tasks.items[0].unseen || a.panel.current != a.tasks.items[0].id {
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

func newVoiceTaskCard(t *testing.T, helperOptions string) (*sessionApp, *ui.Tester, *[]*fakeTask) {
	t.Helper()
	_, keys, _ := fileSetup(t, "more detail", &fakeChat{text: "More detail."})
	a := newSessionApp(t, helperOptions, func(s *settings.Settings) {
		s.Audio.Sounds = false
		s.Features.Task = settings.Hotkey{Keys: "RightShift", Trigger: settings.TriggerTap}
		s.Features.TasksOn, s.Features.TaskTold = true, true
	}, keys)
	runs := fakeTasks(t, a.app)
	a.taskSpoken("write a plan", "", panelNotes, "original", "")
	a.sendTask()
	a.pump("the task", func() bool { return len(a.tasks.items) == 1 && !a.tasks.sending })
	tt := hudTester(func(c *ui.Context) {
		state := a.taskPanelModel(time.Now())
		taskPanelView(c, &state, a.app, &a.tasksUI, a.taskPanelLook())
	}, panelCardW+2*layout.Pad, panelCardH+2*layout.Pad)
	tt.SetFocused(true)
	return a, tt, runs
}

// Drive the actual card controls and session manager, with fake audio and ASR.
func TestTaskCardVoice(t *testing.T) {
	a, tt, runs := newVoiceTaskCard(t, helpertest.Opt("selection", "unrelated text"))
	item := a.tasks.items[0]
	checkCard := func() {
		t.Helper()
		if !a.panelVisible() || !a.panel.draft || a.panel.current != item.id || a.overlayModeNow() != ovHidden {
			t.Fatalf("lost the task card in %s (%+v): %v, %v", a.sess.State, a.sess.Problem, a.panelVisible(), a.overlayModeNow())
		}
	}
	a.setTaskCapsule(true)
	click(t, tt, a.taskPanelModel(time.Now()).Capsule.Text)
	a.pump("opening task card", func() bool { return a.panel.open })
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

// An approval can open a card without selecting it. Speaking on that card
// should keep it open just like typing a follow-up.
func TestTaskCardVoiceAfterRefusal(t *testing.T) {
	a, tt, runs := newVoiceTaskCard(t, helpertest.Opt("selection", "unrelated text"))
	item, run := a.tasks.items[0], (*runs)[0]
	for i, id := range []string{"first", "second", "third"} {
		if i > 0 {
			click(t, tt, "Close")
			a.pump("folding task card", func() bool { return !a.panel.open })
		}
		step := harness.Step{ID: id, Tool: "write", Detail: "report.txt", Input: `{"file_path":"/tmp/report.txt"}`}
		change(a.app, item, func(s *harness.Snapshot) {
			s.State, s.Asks = harness.Asking, []harness.Ask{{ID: id, Step: step}}
			s.Steps = append(s.Steps, step)
		})
		if !a.panel.open || a.panel.keyed || a.panel.current != item.id {
			t.Fatal("approval should open on the original task without taking focus")
		}
		a.panelFocused(true)
		click(t, tt, "Don't allow")
		if run.did[len(run.did)-1] != "refuse "+id {
			t.Fatal(run.did)
		}
		change(a.app, item, func(s *harness.Snapshot) {
			s.State, s.Asks = harness.Working, nil
			s.Steps[len(s.Steps)-1].Denied = true
		})
		a.panelFocused(true)
		click(t, tt, "Record")
		a.pump("recording", func() bool { return a.sess.State == session.Recording })
		a.speak()
		click(t, tt, "Stop recording")
		a.pump("review", func() bool { return a.sess.State.Ended() })
		if a.tasks.to != item.id || a.tasksUI.draft != "More detail." || len(run.said) != i+1 {
			t.Fatalf("unexpected voice draft %q for %q", a.tasksUI.draft, a.tasks.to)
		}
		click(t, tt, "Send")
		a.pump("follow-up", func() bool { return !a.tasks.sending })
		frames(tt)
		t.Logf("%s: sent=%d open=%v stop=%v", id, len(run.said), a.panel.open, hasExact(tt, "Stop"))
		if !a.panel.open || !a.panelVisible() || a.panel.current != item.id || !hasExact(tt, "Stop") {
			t.Fatal("voice follow-up lost the original card or Stop")
		}
		if len(*runs) != 1 || len(run.said) != i+2 || run.said[i+1].words != "More detail." || item.target != panelNotes || item.field != "original" {
			t.Fatal("wrong conversation, words or insertion target")
		}
	}
}

func TestTaskVoiceBlurKeepsKeyboardOutside(t *testing.T) {
	a, tt, _ := newVoiceTaskCard(t, "")
	a.setTaskCapsule(true)
	click(t, tt, a.taskPanelModel(time.Now()).Capsule.Text)
	a.pump("opening task card", func() bool { return a.panel.open })
	click(t, tt, "Record")
	a.pump("voice draft", func() bool { return a.sess.State == session.Recording })
	a.prefs.Features.ReturnFinishes = true
	a.panelFocused(true)
	if !a.panel.keyed || !a.returnFinishes() {
		t.Fatal("clicking the task editor should give it the keyboard and keep Return bound")
	}
	a.speak()
	a.panelFocused(false)
	if a.returnFinishes() || a.panel.keyed {
		t.Fatal("leaving the task editor should release Return to the front app")
	}
	tap(a, hotkey.Task, textEditApp)
	a.pump("late draft", func() bool { return a.sess.State.Ended() })
	if a.panel.keyed || a.tasksUI.focusDraft || a.tasksUI.draft != "More detail." || !a.panelVisible() {
		t.Fatalf("draft %q, keyed %v, focus %v", a.tasksUI.draft, a.panel.keyed, a.tasksUI.focusDraft)
	}
}

func TestTaskFromMeetingAppWithoutVoxtMeeting(t *testing.T) {
	for _, bundle := range []string{"us.zoom.xos", "zoom.us", "com.microsoft.teams2", "com.electron.lark", "com.tinyspeck.slackmacgap"} {
		t.Run(bundle, func(t *testing.T) {
			a, _, _ := newVoiceTaskCard(t, helpertest.Opt("front", bundle))
			chat := proto.App{PID: 591, BundleID: bundle}
			a.front = chat
			tap(a, hotkey.Task, chat)
			a.pump("task", func() bool { return a.sess.State == session.Recording })
			a.speak()
			if a.returnFinishes() || strings.Contains(a.hotkeysSent, `"id":"finish"`) || a.meetingActive() {
				t.Fatal("Return must stay in chat without a Voxt meeting")
			}
			tap(a, hotkey.Task, chat)
			a.pump("draft", func() bool { return a.sess.State.Ended() })
			if a.panel.keyed || !a.panel.open || !a.panel.draft || a.tasksUI.draft == "" {
				t.Fatalf("keyboard %v, draft %q", a.panel.keyed, a.tasksUI.draft)
			}
		})
	}
}

func TestTaskFromZoomRespectsDisabledReturn(t *testing.T) {
	a, _, _ := newVoiceTaskCard(t, "")
	a.prefs.Features.ReturnFinishes = false
	zoom := proto.App{PID: 591, BundleID: "us.zoom.xos", Name: "Zoom"}
	a.front = zoom
	tap(a, hotkey.Task, zoom)
	a.pump("task", func() bool { return a.sess.State == session.Recording })
	a.speak()
	if a.returnFinishes() || strings.Contains(a.hotkeysSent, `"id":"finish"`) {
		t.Fatal("Return should stay unbound when disabled")
	}
	tap(a, hotkey.Task, zoom)
	a.pump("draft", func() bool { return a.sess.State.Ended() })
	if a.panel.keyed || a.tasksUI.draft == "" {
		t.Fatalf("keyboard %v, draft %q", a.panel.keyed, a.tasksUI.draft)
	}
}

func TestTranscribeBesideTaskPanel(t *testing.T) {
	for _, mode := range []string{"hidden", "folded", "open"} {
		t.Run(mode, func(t *testing.T) {
			a, tt, runs := newVoiceTaskCard(t, helpertest.Opt("front", textEditApp.BundleID))
			if mode != "hidden" {
				a.setTaskCapsule(true)
			}
			if a.panelVisible() != (mode != "hidden") {
				t.Fatal("unexpected folded task visibility")
			}
			if mode == "open" {
				click(t, tt, a.taskPanelModel(time.Now()).Capsule.Text)
				a.pump("opening task card", func() bool { return a.panel.open })
			}
			a.updateSettings(func(s *settings.Settings) { s.Dictionary.Enabled = true; s.Features.Task = settings.Hotkey{} })
			tap(a, "transcribe/0", textEditApp)
			a.pump("dictation", func() bool { return a.sess.State == session.Recording })
			if a.sess.Task || a.panelVisible() {
				t.Fatal("task panel took over ordinary dictation")
			}
			a.speak()
			tap(a, "transcribe/0", textEditApp)
			a.pump("insertion", func() bool { return a.sess.State.Ended() })
			if p := a.pasted(); len(p) != 1 || p[0].TargetPID != textEditApp.PID || p[0].Text == "" {
				t.Fatalf("ordinary dictation did not reach the editor: %+v", p)
			}
			if len((*runs)[0].said) != 1 || a.tasksUI.draft != "" {
				t.Fatal("dictation went to the task")
			}
		})
	}
}

func TestSessionTaskHoldRelease(t *testing.T) {
	_, keys, _ := fileSetup(t, "tidy the folder", &fakeChat{text: "Tidy the folder."})
	a := newSessionApp(t, "", func(s *settings.Settings) {
		s.Audio.Sounds = false
		s.Features.TasksOn, s.Features.TaskTold = true, true
		s.Features.Task = settings.Hotkey{Keys: "RightShift", Trigger: settings.TriggerLong}
	}, keys)
	for _, b := range a.hotkeyPlan().Bindings {
		if b.ID != hotkey.Task {
			continue
		}
		if b.Behavior != proto.BehaviorLongPress {
			t.Fatalf("task binding %+v", b)
		}
		ev := proto.HotkeyEventParams{Binding: b.ID, Behavior: b.Behavior, Phase: proto.PhaseDown, Front: &panelNotes}
		a.hotkeyFired(ev)
		a.pump("recording", func() bool { return a.sess.Task && a.sess.State == session.Recording })
		a.speak()
		ev.Phase = proto.PhaseUp
		a.hotkeyFired(ev)
		a.pump("draft after release", func() bool { return a.tasksUI.draft != "" })
		if a.tasksUI.draft != "Tidy the folder." || len(a.tasks.items) != 0 {
			t.Fatalf("draft %q, tasks %d", a.tasksUI.draft, len(a.tasks.items))
		}
		return
	}
	t.Fatal("missing task binding")
}

func TestTaskSwitchToChatKeepsKeyboardOutside(t *testing.T) {
	a, _, _ := newVoiceTaskCard(t, helpertest.Opt("front", textEditApp.BundleID))
	a.front = textEditApp
	tap(a, hotkey.Task, textEditApp)
	a.pump("task", func() bool { return a.sess.State == session.Recording })
	a.speak()
	a.helperNotified(appActivated(proto.App{PID: 592, BundleID: "com.microsoft.teams2"}))
	if a.returnFinishes() || strings.Contains(a.hotkeysSent, `"id":"finish"`) {
		t.Fatal("Return must follow the switch to chat")
	}
	tap(a, hotkey.Task, a.front)
	a.pump("draft", func() bool { return a.sess.State.Ended() })
	if a.panel.keyed || a.tasksUI.focusDraft || a.tasksUI.draft == "" {
		t.Fatalf("keyboard %v, focus %v, draft %q", a.panel.keyed, a.tasksUI.focusDraft, a.tasksUI.draft)
	}
}

func TestSwitchedTaskOpensMissingDraftWithoutFocus(t *testing.T) {
	a, _, _ := newVoiceTaskCard(t, helpertest.Opt("front", textEditApp.BundleID))
	a.front = textEditApp
	tap(a, hotkey.Task, textEditApp)
	a.pump("task", func() bool { return a.sess.State == session.Recording })
	a.speak()
	a.panel.open, a.panel.draft = false, false
	a.helperNotified(appActivated(proto.App{PID: 593, BundleID: "com.apple.Notes"}))
	if strings.Contains(a.hotkeysSent, `"id":"finish"`) {
		t.Fatal("switching to Notes should release Return")
	}
	tap(a, hotkey.Task, a.front)
	a.pump("draft", func() bool { return a.sess.State.Ended() })
	if !a.panel.open || !a.panel.draft || a.panel.keyed || a.tasksUI.focusDraft || a.tasksUI.draft == "" {
		t.Fatalf("open %v, draft %v, keyed %v, text %q", a.panel.open, a.panel.draft, a.panel.keyed, a.tasksUI.draft)
	}
}

func TestTaskShortcutKeepsRecording(t *testing.T) {
	for _, name := range []string{"another app", "blurred panel", "blurred editor", "double tap", "not ready"} {
		t.Run(name, func(t *testing.T) {
			_, keys, _ := fileSetup(t, "additional words", &fakeChat{text: "Additional words."})
			a := newSessionApp(t, helpertest.Opt("front", textEditApp.BundleID), func(s *settings.Settings) {
				s.Audio.Sounds = false
				s.Features.Task = settings.Hotkey{Keys: "RightShift", Trigger: settings.TriggerTap}
				if name == "double tap" {
					s.Features.Task.Trigger = settings.TriggerDouble
				}
				s.Features.TasksOn, s.Features.TaskTold = true, true
			}, keys)
			fakeTasks(t, a.app)
			a.tasks.missing, a.tasks.noKey = false, false
			a.listenForTaskShortcut()
			a.taskSpoken("keep this draft", "", textEditApp, "", "")
			a.tasksUI.draftFocused = true
			front := proto.App{BundleID: selfBundleID}
			behavior := proto.BehaviorTap
			switch name {
			case "another app":
				front = textEditApp
			case "blurred panel":
				a.panel.keyed = false
			case "blurred editor":
				a.tasksUI.draftFocused = false
			case "double tap":
				behavior = proto.BehaviorDoubleTap
			case "not ready":
				a.prefs.Features.TaskTold = false
			}
			if v := a.taskPanelModel(a.now()); !a.taskInFront() || !a.panelVisible() || !v.Quick || v.Draft.Ready != (name != "not ready") {
				t.Fatalf("invalid setup: quick=%t ready=%t", v.Quick, v.Draft.Ready)
			}
			a.hotkeyFired(proto.HotkeyEventParams{Binding: hotkey.Task, Phase: proto.PhaseTrigger, Behavior: behavior, Front: &front})
			a.pump("task recording", func() bool { return a.sess.State == session.Recording || a.tasks.sending || len(a.tasks.items) > 0 })
			if a.tasks.sending || len(a.tasks.items) != 0 || !a.sess.Task || !a.sess.State.Live() || a.tasksUI.draft != "keep this draft" {
				t.Fatalf("expected recording and intact draft, got %v, %q, %d sends", a.sess.State, a.tasksUI.draft, len(a.tasks.items))
			}
			a.cancelSession()
		})
	}
}

func TestFocusedTaskShortcutsAppendSpeech(t *testing.T) {
	for _, binding := range []string{hotkey.Task, "transcribe/0"} {
		t.Run(binding, func(t *testing.T) {
			a, tt, runs := newVoiceTaskCard(t, helpertest.Opt("selection", "unrelated text"))
			a.prefs.Features.StrictShortcuts = true
			item := a.tasks.items[0]
			a.panelShowTask(item.id)
			self := proto.App{BundleID: selfBundleID}
			for _, want := range []string{"More detail.", "More detail.\nMore detail."} {
				prev := a.sess.ID
				tap(a, binding, self)
				a.pump("focused recording", func() bool { return a.sess.ID != prev && a.sess.State == session.Recording })
				if !a.taskVoiceOnCard() || a.tasks.heardFor != item.id {
					t.Fatal("recording bypassed the selected task")
				}
				a.speak()
				tap(a, binding, self)
				a.pump("recognized follow-up", func() bool { return a.sess.State.Ended() })
				frames(tt)
				if a.tasks.to != item.id || a.tasksUI.draft != want || a.tasks.selection.Text != "" || len((*runs)[0].said) != 1 {
					t.Fatalf("draft=%q selection=%q sent=%d", a.tasksUI.draft, a.tasks.selection.Text, len((*runs)[0].said))
				}
			}
			tt.Key(0, ui.KeyEnter)
			frames(tt)
			a.pump("confirmed follow-up", func() bool { return !a.tasks.sending })
			if len(*runs) != 1 || len((*runs)[0].said) != 2 || item.field != "original" || item.target != panelNotes {
				t.Fatalf("lost conversation or insertion target: %q %+v", item.field, item.target)
			}
		})
	}
}

// As in Rewrite, Return during the recording ends it and sends what was said.
func TestTaskReturnSendsWhileRecording(t *testing.T) {
	for _, via := range []string{"card", "global"} {
		t.Run(via, func(t *testing.T) {
			a, tt, runs := newVoiceTaskCard(t, "")
			a.prefs.Features.ReturnFinishes = true
			a.setTaskCapsule(true)
			click(t, tt, a.taskPanelModel(time.Now()).Capsule.Text)
			a.pump("opening task card", func() bool { return a.panel.open })
			click(t, tt, "Record")
			a.pump("the recording", func() bool { return a.sess.State == session.Recording })
			a.panelFocused(true)
			a.speak()
			frames(tt)
			if via == "card" {
				tt.Key(0, ui.KeyEnter)
				frames(tt)
			} else {
				a.hotkeyFired(proto.HotkeyEventParams{Binding: hotkey.FinishID, Phase: proto.PhaseTrigger, Behavior: proto.BehaviorTap})
			}
			a.pump("the words to go", func() bool { return len((*runs)[0].said) == 2 })
			if said := (*runs)[0].said[1].words; said != "More detail." || a.tasksUI.draft != "" {
				t.Fatalf("sent %q, draft %q", said, a.tasksUI.draft)
			}
		})
	}
}

// Return asks to send what was said. With the draft turned to another task
// before the words arrive, what waits there is not sent in their place.
func TestTaskReturnSendsNothingElse(t *testing.T) {
	a, tt, runs := newVoiceTaskCard(t, "")
	a.prefs.Features.ReturnFinishes = true
	a.setTaskCapsule(true)
	click(t, tt, a.taskPanelModel(time.Now()).Capsule.Text)
	a.pump("opening task card", func() bool { return a.panel.open })
	click(t, tt, "Record")
	a.pump("the recording", func() bool { return a.sess.State == session.Recording })
	a.panelFocused(true)
	a.speak()
	frames(tt)
	tt.Key(0, ui.KeyEnter)
	a.talkToTask("")
	a.tasksUI.draft = "not said"
	a.pump("the end", func() bool { return a.sess.State.Ended() })
	a.drain(200 * time.Millisecond)
	if len((*runs)[0].said) != 1 || len(a.tasks.items) != 1 || a.tasksUI.draft != "not said" {
		t.Fatalf("sent %d times, %d tasks, draft %q", len((*runs)[0].said), len(a.tasks.items), a.tasksUI.draft)
	}
}

// With "Return ends recording" off, Return neither ends a recording nor
// sends: in the field or out of it.
func TestTaskReturnKeepsRecordingWhenSwitchedOff(t *testing.T) {
	a, tt, runs := newVoiceTaskCard(t, "")
	a.updateSettings(func(s *settings.Settings) { s.Features.ReturnFinishes = false })
	a.pump("the setting", func() bool { return !a.prefs.Features.ReturnFinishes })
	a.setTaskCapsule(true)
	click(t, tt, a.taskPanelModel(time.Now()).Capsule.Text)
	a.pump("opening task card", func() bool { return a.panel.open })
	click(t, tt, "Record")
	a.pump("the recording", func() bool { return a.sess.State == session.Recording })
	a.panelFocused(true)
	a.speak()
	frames(tt)
	said := func() (n int) {
		for _, run := range *runs {
			n += len(run.said)
		}
		return n
	}
	before := said()
	for _, inField := range []bool{true, false} {
		if !inField {
			click(t, tt, "Working out how to do it…")
			if tt.Focused("Task") {
				t.Fatal("the field still has the keyboard")
			}
		}
		tt.Key(0, ui.KeyEnter)
		frames(tt)
		a.drain(200 * time.Millisecond)
		if a.sess.State != session.Recording || a.tasks.sendHeard != "" || said() != before {
			t.Fatalf("in field %v: state %v, send asked %q", inField, a.sess.State, a.tasks.sendHeard)
		}
	}
	tt.Key(ui.Cmd, ui.KeyEnter) // still sends, as on the Rewrite card
	a.pump("the send", func() bool { return a.sess.State.Ended() && said() == before+1 })
}
