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
	home      proto.App
	spoken    bool
	quick     bool
	inputs    *taskInputs
	next      *waitingTaskDraft // Another new draft, if late speech was already waiting.
}

// taskSpeech is what the user said to a task.
type taskSpeech struct {
	text, selection string
	target          proto.App // where the result can be inserted, with field
	field           string
	home            proto.App // the app that the user was in
}

func (a *app) currentTaskDraft() waitingTaskDraft {
	return waitingTaskDraft{a.tasksUI.draft, a.tasks.selection, a.tasks.target, a.tasks.field, a.tasks.home, a.tasks.spoken, a.tasks.quick, a.tasks.inputs, nil}
}

func (a *app) showTaskDraft(d waitingTaskDraft) {
	a.tasks.quick, a.tasks.inputs = d.quick, d.inputs
	a.tasksUI.draft, a.tasksUI.draftSel = d.text, nil
	a.tasks.selection, a.tasks.target, a.tasks.field, a.tasks.home, a.tasks.spoken = d.selection, d.target, d.field, d.home, d.spoken
	a.syncTaskComposing()
}

func (d *waitingTaskDraft) appendSpeech(said taskSpeech) {
	d.text = strings.TrimSpace(strings.TrimSpace(d.text) + "\n" + said.text)
	d.target, d.field, d.home, d.spoken = said.target, said.field, said.home, true
	if selection := strings.TrimSpace(said.selection); selection != "" {
		d.selection = taskSelection{Text: selection, App: said.target.Name}
		if r := []rune(selection); len(r) > taskSelectionRunes {
			d.selection.Text, d.selection.Cut = string(r[:taskSelectionRunes]), true
		}
	}
}

// Keep late recognition with the task selected at the start of recording.
// Another task may be open even when its editor is still empty.
func (a *app) keepLateSpeech(to string, said taskSpeech) bool {
	if to == a.tasks.to {
		return false
	}
	if to == "" {
		a.parkTaskSpeech(&a.tasks.newDraft, said)
		return true
	}
	item := a.task(to)
	if item == nil {
		if to == a.tasks.sendingTo {
			return false // A first send can still be starting.
		}
		a.showNotice(sessionNotice{text: i18n.T("The task was deleted. Your speech was not added."), warn: true})
		return true
	}
	draft := strings.TrimSpace(a.tasksUI.draft)
	// During a send, keep adding to the parked draft instead of opening a second copy.
	canFollowSend := draft != "" && draft == a.tasks.sendingDraft && item.waitingDraft == nil
	// An empty editor can still belong to the tab selected since recording.
	switched := a.taskInFront() && a.panel.current != "" && a.panel.current != to
	if a.tasks.to == "" && (!a.hasTaskDraft() && !switched || canFollowSend) {
		if item.waitingDraft != nil {
			a.showTaskDraft(*item.waitingDraft)
			a.tasks.to, item.waitingDraft = to, nil
		}
		return false
	}
	a.parkTaskSpeech(&item.waitingDraft, said)
	return true
}

func (a *app) parkTaskSpeech(slot **waitingTaskDraft, said taskSpeech) {
	if *slot == nil {
		*slot = &waitingTaskDraft{}
	}
	(*slot).appendSpeech(said)
	a.showNotice(sessionNotice{text: i18n.T("Draft kept in Vocode"), info: true})
}

// The idle panel already shows its input. Bind the editor on the first edit,
// without taking the keyboard from the source application on a result.
func (a *app) editTaskDraft(to string) {
	if strings.TrimSpace(a.tasksUI.draft) == "" {
		// Replacing the instruction clears its selection, not explicit file choices.
		a.showTaskDraft(waitingTaskDraft{quick: a.tasks.quick, inputs: a.tasks.inputs})
	}
	a.syncTaskComposing()
	if to != "" && a.panel.open && !a.panel.draft && a.panel.current == to && a.panelVisible() {
		// Typing in an auto-opened card selects it just like a manual open.
		a.tasks.to, a.panel.draft, a.panel.selected = to, true, true
		a.syncHotkeys()
	}
}

func (a *app) clearEmptyTaskDraft() {
	if !a.hasTaskDraft() {
		a.showTaskDraft(waitingTaskDraft{})
	}
}

func (a *app) reviewNewTask() {
	next := a.tasks.newDraft
	if next == nil || a.tasks.sending {
		return
	}
	a.tasks.newDraft = next.next
	if !a.parkTaskDraft() {
		a.tasks.newDraft = next
		return
	}
	a.showTaskDraft(*next)
	a.tasks.to, a.tasks.problem, a.tasksUI.focusDraft = "", nil, true
}

func (a *app) parkTaskDraft() bool {
	a.clearEmptyTaskDraft()
	if !a.hasTaskDraft() {
		return true
	}
	current := a.currentTaskDraft()
	if a.tasks.to == "" {
		current.next = a.tasks.newDraft
		a.tasks.newDraft = &current
		return true
	}
	previous := a.task(a.tasks.to)
	if previous == nil {
		a.showNotice(sessionNotice{text: i18n.T("Send or clear the current draft first."), info: true})
		return false
	}
	previous.waitingDraft = &current
	return true
}

// Only an explicit Make it a new task moves the current words to a new task.
func (a *app) switchTaskDraft(id string) bool {
	if id == a.tasks.to {
		return true
	}
	item := a.task(id)
	if item == nil {
		a.clearEmptyTaskDraft()
		return true
	}
	// A follow-up can be redirected while the first task is still starting.
	if a.tasks.sending && a.task(a.tasks.to) == nil && item.waitingDraft == nil {
		return true
	}
	if a.tasks.sending || !a.parkTaskDraft() {
		return false
	}
	var next waitingTaskDraft
	if item.waitingDraft != nil {
		next = *item.waitingDraft
		item.waitingDraft = nil
	}
	a.showTaskDraft(next)
	return true
}
