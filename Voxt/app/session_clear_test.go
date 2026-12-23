package main

import (
	"testing"

	"github.com/egoist/mygo"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
)

func TestClearSessionsKeepsHistory(t *testing.T) {
	dir := t.TempDir()
	t.Run("before restart", func(t *testing.T) {
		a := twoSessions(t, dir)
		original := clearSessionsDialog
		t.Cleanup(func() { clearSessionsDialog = original })
		confirm, calls := false, 0
		clearSessionsDialog = func(opts mygo.MessageOptions) (mygo.MessageResult, error) {
			calls++
			if opts.Message != "Clear all 2 sessions?" || len(opts.Buttons) != 2 || opts.Buttons[0] != "Cancel" || opts.DefaultButton != 0 || opts.CancelButton != 0 {
				t.Fatalf("unexpected confirmation: %+v", opts)
			}
			if confirm {
				return mygo.MessageResult{Button: 1}, nil
			}
			return mygo.MessageResult{}, nil
		}
		labels, items := menuLabels(a)
		last := len(items) - 1
		if labels[last] != "Clear all sessions…" {
			t.Fatalf("menu: %q", labels)
		}
		a.box.text = "unfinished"
		items[last].Click(items[last], nil)
		a.askClearSessions()
		a.pump("cancel", func() bool { return !a.clearingSessions })
		if calls != 1 || len(a.slots) != 2 || a.box.text != "unfinished" {
			t.Fatal("cancel lost the draft or opened duplicate dialogs")
		}
		confirm = true
		a.askClearSessions()
		a.box.text = "edited while confirming"
		a.pump("ignore stale confirmation", func() bool { return !a.clearingSessions })
		if len(a.slots) != 2 || a.box.text != "edited while confirming" {
			t.Fatal("stale confirmation cleared new work")
		}
		previous := a.slotSeq
		a.askClearSessions()
		a.pump("clear sessions", func() bool { return !a.clearingSessions })
		if len(a.slots) != 1 || a.slot <= previous || a.slots[0].id != a.slot || a.box.open || a.answer.open || a.under.open || a.renaming || a.followUp != "" {
			t.Fatal("expected one fresh session with no cards")
		}
		if len(a.history()) != 2 {
			t.Fatal("clearing sessions deleted history")
		}
		a.pump("only the fresh session saved", func() bool { return savedDoc(t, a) == a.sessionsSaved })
	})
	a, _ := keptApp(t, dir, "", &fakeChat{}, "", true)
	if len(a.slots) != 1 || a.slots[0].answer.open || a.slots[0].title != "" || len(a.history()) != 2 {
		t.Fatal("restart restored cleared cards or lost history")
	}
}

func TestClearSessionsWhileBusy(t *testing.T) {
	a := &app{slots: []parkedSlot{{id: 0}, {id: 1}}}
	a.prefs.Features.SessionsOn = true
	original := clearSessionsDialog
	t.Cleanup(func() { clearSessionsDialog = original })
	clearSessionsDialog = func(mygo.MessageOptions) (mygo.MessageResult, error) {
		t.Fatal("confirmation opened during work")
		return mygo.MessageResult{}, nil
	}
	a.sess.State = session.Recording
	a.askClearSessions()
	a.sess.State = session.Idle
	a.bgID = "stream"
	a.askClearSessions()
	a.bgID = ""
	a.answer.inserting = true
	a.askClearSessions()
	if len(a.slots) != 2 || !a.answer.inserting || a.clearingSessions {
		t.Fatal("busy sessions changed")
	}
}

func TestClearSessionsKeepsTaskDraft(t *testing.T) {
	a := twoSessions(t, t.TempDir())
	a.tasksUI.draft = "unfinished task"
	original := clearSessionsDialog
	t.Cleanup(func() { clearSessionsDialog = original })
	clearSessionsDialog = func(mygo.MessageOptions) (mygo.MessageResult, error) { return mygo.MessageResult{Button: 1}, nil }
	a.askClearSessions()
	a.pump("clear sessions", func() bool { return !a.clearingSessions })
	if len(a.sessions()) != 1 || a.tasksUI.draft != "unfinished task" {
		t.Fatal("clearing conversations must preserve the task draft")
	}
}
