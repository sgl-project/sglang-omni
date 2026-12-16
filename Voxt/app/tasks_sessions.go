package main

import (
	"slices"
	"strings"

	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
)

// Tasks share the session strip, not the lifetime of a Rewrite answer.
// Keep the underlying box (including its draft) intact while a task shows.
func (a *app) taskInFront() bool {
	return a.prefs.Features.TasksOn && a.panel.selected && a.panel.open && !a.tasksWatched()
}

func (a *app) taskSessionChips(panel bool) []sessionChipViewState {
	chips := a.sessionChips()
	if len(chips) == 0 || !a.prefs.Features.TasksOn {
		return chips
	}
	if panel {
		for i := range chips {
			chips[i].Current, chips[i].Renaming = false, false
		}
	}
	add := func(id, title, tone string) {
		// Negative scroll markers never enter the persisted session list.
		chip := sessionChipViewState{ID: -len(chips), Task: true, TaskID: id, Tone: tone, Current: panel && a.panel.current == id}
		chip.Title = cutTitle(oneLine(plainText(title)), sessionShortMax)
		if chip.Title != title {
			chip.Full = title
		}
		chips = append(chips, chip)
	}
	for _, item := range a.panelTasks() {
		_, tone := taskStatus(i18n.CurrentTranslator(), item.snap)
		add(item.id, item.title(), tone)
	}
	if a.panel.draft && a.tasks.to == "" {
		add("", i18n.T("Task"), "")
	}
	return chips
}

// Session shortcuts follow the visible strip, including tasks. A task's
// position can change, so only its stable ID is used beyond this point.
func (a *app) sessionShortcut(n int, next bool) {
	if !a.prefs.Features.TasksOn || !a.prefs.Features.SessionsOn || len(a.panel.ids) == 0 && !a.panel.draft {
		list := a.sessions()
		if next {
			n = (a.slotIndex(a.slot) + 1) % len(list)
		}
		if n < len(list) {
			a.showSession(list[n].id)
		}
		return
	}
	chips := a.taskSessionChips(a.panel.open && a.panelVisible())
	if next {
		current := slices.IndexFunc(chips, func(chip sessionChipViewState) bool { return chip.Current })
		n = (current + 1) % len(chips)
	}
	if n >= len(chips) {
		return
	}
	if chip := chips[n]; chip.Task {
		a.switchTaskSession(chip.TaskID)
	} else {
		a.showSession(chip.ID)
	}
}

func (a *app) switchTaskSession(id string) {
	p := &a.panel
	if !a.prefs.Features.SessionsOn || !a.prefs.Features.TasksOn || a.sess.State.Live() || a.tasks.sending || a.answer.inserting || a.renaming {
		return
	}
	if id == "" {
		if !p.draft || a.tasks.to != "" {
			return
		}
	} else if !slices.Contains(p.ids, id) || a.task(id) == nil {
		return
	}
	if id != a.tasks.to && (strings.TrimSpace(a.tasksUI.draft) != "" || a.tasks.selection.Text != "" || a.tasks.spoken) {
		// An unsubmitted first task has no owner to park its text on.
		previous := a.task(a.tasks.to)
		if previous == nil {
			a.showNotice(sessionNotice{text: i18n.T("Send or clear the current draft first."), info: true})
			return
		}
		draft := a.currentTaskDraft()
		previous.waitingDraft = &draft
		a.showTaskDraft(waitingTaskDraft{})
		a.tasks.to = ""
	}
	draft := p.draft && a.tasks.to == id
	if item := a.task(id); item != nil && item.waitingDraft != nil {
		a.showTaskDraft(*item.waitingDraft)
		a.tasks.to, item.waitingDraft = id, nil
		draft = true
	}
	if !draft && a.tasksUI.draft == "" {
		a.tasks.to = ""
	}
	p.seq++
	p.selected, p.open, p.pinned, p.keyed = true, true, true, true
	p.current, p.draft, p.question = id, draft, 0
	a.tasksUI.focusDraft = draft
	a.overlaySync()
}
