package main

import (
	"strings"

	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
)

// A draft that had to wait for another task's editor. Never written to history.
type waitingTaskDraft struct {
	text      string
	selection taskSelection
	target    proto.App
	field     string
	spoken    bool
}

func (a *app) currentTaskDraft() waitingTaskDraft {
	return waitingTaskDraft{a.tasksUI.draft, a.tasks.selection, a.tasks.target, a.tasks.field, a.tasks.spoken}
}

func (a *app) showTaskDraft(d waitingTaskDraft) {
	a.tasksUI.draft, a.tasksUI.draftSel = d.text, nil
	a.tasks.selection, a.tasks.target, a.tasks.field, a.tasks.spoken = d.selection, d.target, d.field, d.spoken
}

func (d *waitingTaskDraft) appendSpeech(text, selection string, target proto.App, field string) {
	d.text = strings.TrimSpace(strings.TrimSpace(d.text) + "\n" + text)
	d.target, d.field, d.spoken = target, field, true
	if selection = strings.TrimSpace(selection); selection != "" {
		d.selection = taskSelection{Text: selection, App: target.Name}
		if r := []rune(selection); len(r) > taskSelectionRunes {
			d.selection.Text, d.selection.Cut = string(r[:taskSelectionRunes]), true
		}
	}
}

// Keep late recognition with the task selected at the start of recording.
// Another task may be open even when its editor is still empty.
func (a *app) keepLateSpeech(to, text, selection string, target proto.App, field string) bool {
	if to == "" || to == a.tasks.to {
		return false
	}
	item := a.task(to)
	if item == nil {
		// A first send can still be starting. Never recreate a removed task.
		return to != a.tasks.sendingTo
	}
	draft := strings.TrimSpace(a.tasksUI.draft)
	if a.tasks.to == "" && (draft == "" || draft == a.tasks.sendingDraft) {
		if item.waitingDraft != nil && draft == "" {
			a.showTaskDraft(*item.waitingDraft)
			a.tasks.to, item.waitingDraft = to, nil
		}
		return false
	}
	if item.waitingDraft == nil {
		item.waitingDraft = &waitingTaskDraft{}
	}
	item.waitingDraft.appendSpeech(text, selection, target, field)
	a.showNotice(sessionNotice{text: i18n.T("Draft kept in Tasks"), info: true})
	return true
}

// Switching back to a delayed reply must not take the current editor's
// words or its insertion target along. An explicit Make it a new task
// still moves the displayed words, as before.
func (a *app) switchTaskDraft(id string) bool {
	if id == "" || id == a.tasks.to {
		return true
	}
	item := a.task(id)
	if item == nil {
		return true
	}
	previous := a.task(a.tasks.to)
	if item.waitingDraft == nil && !(previous != nil && a.sess.Task && a.sess.State.Live()) {
		return true
	}
	if a.tasks.sending {
		return false
	}
	current := a.currentTaskDraft()
	if strings.TrimSpace(current.text) != "" {
		if previous == nil {
			a.showNotice(sessionNotice{text: i18n.T("Send or clear the current draft first."), info: true})
			return false
		}
		previous.waitingDraft = &current
	}
	var next waitingTaskDraft
	if item.waitingDraft != nil {
		next = *item.waitingDraft
		item.waitingDraft = nil
	}
	a.showTaskDraft(next)
	return true
}
