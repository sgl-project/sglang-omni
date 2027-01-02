package main

import (
	"testing"

	"github.com/egoist/mygo/ui"
)

// Return sends while the keyboard is on the card but out of the field.
func TestTaskReturnSendsFromOutsideTheField(t *testing.T) {
	r := newPanelRig(t)
	r.speak("one")
	click(t, r.tt, "~/Voxt Tasks")
	if r.tt.Focused("Task") {
		t.Fatal("the field still has the keyboard")
	}
	r.key(0, ui.KeyEnter)
	if len(r.a.tasks.items) != 1 {
		t.Fatalf("not sent: draft %q", r.a.tasksUI.draft)
	}
}

// The task card sends with the Rewrite card's keys.
func TestTaskSendsWithRewriteKeys(t *testing.T) {
	for _, mods := range []ui.Modifiers{0, ui.Cmd, ui.Ctrl} {
		for _, inField := range []bool{true, false} {
			r := newPanelRig(t)
			r.speak("one")
			if !inField {
				click(t, r.tt, "~/Voxt Tasks")
			}
			r.key(mods, ui.KeyEnter)
			if len(r.a.tasks.items) != 1 {
				t.Errorf("mods %v, in field %v: not sent, draft %q", mods, inField, r.a.tasksUI.draft)
			}
		}
	}
}
