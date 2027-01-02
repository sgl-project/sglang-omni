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
