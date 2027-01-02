package main

import (
	"testing"

	"github.com/egoist/mygo"
	"github.com/egoist/mygo/ui"
)

func TestTaskPanelKeyboardWindow(t *testing.T) {
	desktop := taskPanelWindowOptions(nil, false, false)
	if desktop.Panel || desktop.NonActivating || !desktop.Hidden || !desktop.AlwaysOnTop {
		t.Fatal("desktop task editor must activate on click and start hidden")
	}
	fullscreen := taskPanelWindowOptions(nil, true, false)
	if !fullscreen.Panel || fullscreen.NonActivating {
		t.Fatal("full-screen fallback must accept keyboard input")
	}
}

func TestTaskPanelCapsuleWindowMaterial(t *testing.T) {
	for _, fullscreen := range []bool{false, true} {
		folded := taskPanelWindowOptions(nil, fullscreen, false)
		if folded.Vibrancy != mygo.VibrancyNone {
			t.Errorf("folded capsule (fullscreen=%t) has window material %q, want none", fullscreen, folded.Vibrancy)
		}
		card := taskPanelWindowOptions(nil, fullscreen, true)
		if card.Vibrancy != mygo.VibrancyHUD {
			t.Errorf("open card (fullscreen=%t) has window material %q, want HUD", fullscreen, card.Vibrancy)
		}
	}
}

func TestTaskPanelEditorRefocus(t *testing.T) {
	r := newPanelRig(t)
	item := r.begin("find the date")
	answer(r.a, item, "12 December.")
	click(t, r.tt, r.view().Capsule.Text)
	frames(r.tt)
	mic, ok := r.tt.Find("Record")
	if !ok {
		t.Fatal("missing follow-up editor")
	}
	for i, text := range []string{"hello", "你好"} {
		r.tt.SetFocused(true)
		r.a.panelFocused(true)
		r.tt.ClickAt(mic.X+10+float32(i)*140, mic.Y-25)
		frames(r.tt)
		r.tt.Type(text)
		frames(r.tt)
		r.tt.SetFocused(false)
		r.a.panelFocused(false)
		frames(r.tt)
		if r.view().Focused || !r.view().Open || r.a.tasks.to != item.id {
			t.Fatal("blur must release keyboard and retain the current draft")
		}
	}
	if r.a.tasksUI.draft != "hello你好" || len((*r.runs)[0].said) != 1 {
		t.Fatalf("refocus changed or sent the draft: %q", r.a.tasksUI.draft)
	}
}

// The next task's answer can start with the entire first answer. It is
// a different reply, not more text arriving in the same selection.
func TestTaskPanelSelectionStaysWithItsTask(t *testing.T) {
	r := newPanelRig(t)
	r.a.setSessionsOn(true)
	first, second := r.begin("Which day?"), r.begin("What time?")
	const day = "Tuesday morning"
	const detail = day + " at nine"
	answer(r.a, first, day)
	answer(r.a, second, detail)
	r.a.switchTaskSession(first.id)
	r.a.sgliveSends = func(run taskRun) bool { return run == first.run }
	frames(r.tt)

	box, ok := r.tt.Find(day)
	if !ok {
		t.Fatalf("missing answer in %q", r.tt.Texts())
	}
	y := box.Y + box.H/2
	r.tt.Press(box.X+1, y)
	r.tt.Move(box.X+box.W/2, y)
	r.tt.Release(box.X+box.W-2, y)
	r.a.sgliveSends = nil
	frames(r.tt)
	r.key(ui.Cmd, ui.KeyC)
	if got := r.tt.Clipboard(); got != day {
		t.Fatalf("selected %q, want %q", got, day)
	}

	r.a.sessionShortcut(0, true)
	frames(r.tt)
	if !r.has(detail) {
		t.Fatalf("did not switch to the second answer: %q", r.tt.Texts())
	}
	r.tt.SetClipboard("")
	r.key(ui.Cmd, ui.KeyC)
	if got := r.tt.Clipboard(); got != "" {
		t.Fatalf("selection carried to another task: %q", got)
	}
}
