package main

import (
	"encoding/json"
	"testing"
	"time"

	"github.com/egoist/mygo/ui"
)

func TestTaskPanelRename(t *testing.T) {
	for _, sessions := range []bool{false, true} {
		r := newPanelRig(t)
		a := r.a
		a.setSessionsOn(sessions)
		item := r.begin("original")
		answer(a, item, "result")
		a.panelShowTask(item.id)
		frames(r.tt)
		rename := func(label, text string, key ui.Key) {
			t.Helper()
			r.tt.Advance(time.Second)
			box, ok := r.tt.Find(label)
			if !ok {
				t.Fatalf("missing %q: %v", label, r.tt.Texts())
			}
			for range 2 {
				r.tt.ClickAt(box.X+box.W/2, box.Y+box.H/2)
			}
			frames(r.tt)
			if !r.tt.Focused("Task title") {
				t.Fatalf("title not editing: %v", r.tt.Texts())
			}
			r.tt.Type(text)
			r.tt.Key(0, key)
			frames(r.tt)
		}
		prefix := ""
		if sessions {
			prefix = "2 "
		}
		rename(prefix+"original", "  周报   草稿  ", ui.KeyEnter)
		if !hasExact(r.tt, prefix+"周报 草稿") || !hasExact(r.tt, "original") || len((*r.runs)[0].said) != 1 {
			t.Fatalf("rename changed conversation: %v", r.tt.Texts())
		}
		input := a.taskInput(item, a.now())
		if !taskMatches(input, "周报") || !taskMatches(input, "original") {
			t.Fatal("search lost the name or the original request")
		}
		data, err := json.Marshal(item.saved(a.now()))
		var saved savedTask
		if err != nil || json.Unmarshal(data, &saved) != nil || saved.item().title() != "周报 草稿" {
			t.Fatal("lost saved title")
		}
		rename(prefix+"周报 草稿", "cancel", ui.KeyEscape)
		if !a.panel.open || item.title() != "周报 草稿" {
			t.Fatal("escape closed the card or saved the title")
		}
		rename(prefix+"周报 草稿", "", ui.KeyEnter)
		if item.title() != "original" {
			t.Fatal("empty name should restore automatic title")
		}
	}
}

func TestTaskPanelRenameOtherTab(t *testing.T) {
	r := newPanelRig(t)
	a := r.a
	a.setSessionsOn(false)
	first, second := r.begin("first"), r.begin("second")
	a.talkToTask(first.id)
	r.speak("only for first")
	draft := a.currentTaskDraft()
	box, ok := r.tt.Find("2 second")
	if !ok {
		t.Fatalf("missing second task: %v", r.tt.Texts())
	}
	for range 2 {
		r.tt.ClickAt(box.X+box.W/2, box.Y+box.H/2)
		frames(r.tt)
	}
	if !r.tt.Focused("Task title") {
		t.Fatalf("other tab not editing: %v", r.tt.Texts())
	}
	r.tt.Type("另一个")
	r.key(0, ui.KeyEnter)
	if second.title() != "另一个" || first.title() != "first" || a.panel.current != second.id {
		t.Fatal("renamed or selected the wrong task")
	}
	click(t, r.tt, "1 first")
	if a.currentTaskDraft() != draft {
		t.Fatal("renaming changed a parked draft")
	}
}
