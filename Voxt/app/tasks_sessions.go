package main

import (
	"slices"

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
	chips[0].CanNewTask = true
	if panel {
		for i := range chips {
			chips[i].Current, chips[i].Renaming = false, false
		}
	}
	add := func(id, title, tone string, custom bool) {
		// Negative scroll markers never enter the persisted session list.
		chip := sessionChipViewState{ID: -len(chips), Task: true, TaskID: id, Tone: tone, Current: panel && a.panel.current == id}
		limit := sessionShortMax
		if custom {
			limit = sessionTitleMax
		}
		chip.Title = cutTitle(oneLine(plainText(title)), limit)
		if chip.Title != title {
			chip.Full = title
		}
		chips = append(chips, chip)
	}
	for _, item := range a.panelTasks() {
		_, tone := taskStatus(i18n.CurrentTranslator(), item.visibleSnapshot())
		add(item.id, item.title(), tone, item.name != "")
	}
	if a.tasks.newDraft != nil || a.panel.draft && a.tasks.to == "" {
		add("", i18n.T("New task"), "", false)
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
	if a.prefs.Features.SessionsOn && !a.tasks.sending {
		a.panelShowTask(id)
	}
}

func (a *app) panelShowTask(id string) {
	p := &a.panel
	fromList := id != "" && a.shownPath() == tasksPath
	if !a.prefs.Features.TasksOn || a.sess.State.Live() || a.answer.inserting || a.renaming {
		return
	}
	if id == "" {
		if a.tasks.newDraft != nil {
			a.newPanelTask()
			return
		}
		if !p.draft || a.tasks.to != "" {
			return
		}
	} else if a.task(id) == nil || !fromList && !slices.Contains(p.ids, id) || fromList && a.tasks.sending {
		return
	}
	if !a.tasks.sending && !a.switchTaskDraft(id) {
		return
	}
	draft := p.draft && a.tasks.to == id || !a.tasks.sending && a.hasTaskDraft()
	if !a.tasks.sending {
		if id != a.tasks.to {
			a.tasks.problem = nil
		}
		a.tasks.to = ""
		if draft {
			a.tasks.to = id
		}
	}
	if fromList {
		p.include(id)
		p.fromList = true
	}
	if item := a.task(id); item != nil {
		item.background = false
	}
	p.selected, p.open, p.keyed = true, true, true
	p.current, p.draft, p.question = id, draft, 0
	a.tasksUI.focusDraft = draft
	a.overlaySync()
}

// Closing a tab only removes its panel entry. The Tasks page owns history.
func (a *app) closeTaskTab(id string) {
	a.post(func() {
		p := &a.panel
		if !p.open || a.tasks.sending || a.sess.State.Live() || a.taskVoiceOnCard() {
			return
		}
		if id == "" {
			if p.current == "" && p.draft {
				a.panelFold()
			}
			return
		}
		i := slices.Index(p.ids, id)
		item := a.task(id)
		if i < 0 || item == nil || !item.atRest() {
			return
		}
		if p.current == id {
			if len(p.ids) > 1 {
				next := i + 1
				if next == len(p.ids) {
					next = i - 1
				}
				a.panelShowTask(p.ids[next])
				if p.current == id {
					return
				}
			} else if a.tasks.newDraft != nil {
				a.newPanelTask()
				if p.current == id {
					return
				}
			} else {
				if !a.parkTaskDraft() {
					return
				}
				a.showTaskDraft(waitingTaskDraft{})
				a.tasks.to = ""
				p.keyed, p.hover = false, false
			}
		}
		a.panelDrop(id)
	})
}

// A single capsule represents all panel tabs. Leave history and parked
// follow-ups intact, and never hide work that needs a response or a Stop button.
func (a *app) dismissTaskCapsule() {
	ids := slices.Clone(a.panel.ids)
	a.post(func() {
		p := &a.panel
		if p.open || !slices.Equal(p.ids, ids) || a.tasks.sending || a.sess.State.Live() || a.taskVoiceOnCard() {
			return
		}
		for _, item := range a.panelTasks() {
			if !item.atRest() {
				return
			}
		}
		if !a.parkTaskDraft() {
			return
		}
		a.showTaskDraft(waitingTaskDraft{})
		a.tasks.to = ""
		p.ids, p.current = nil, ""
		p.keyed, p.hover, p.selected, p.fromList = false, false, false, false
		a.overlaySync()
	})
}

func (a *app) newTaskSession() {
	if !a.prefs.Features.TasksOn || a.tasks.sending || a.sess.State.Live() || a.answer.inserting || a.renaming {
		return
	}
	a.newPanelTask()
	a.overlaySync()
}

func (a *app) newRewriteSession() {
	if a.tasks.sending || a.sess.State.Live() || a.answer.inserting || a.renaming {
		return
	}
	target := a.front
	if a.answer.open {
		target = a.answer.target
	}
	old := a.slot
	a.newSession()
	if a.slot != old && !a.box.open {
		a.boxIn(target)
		a.overlaySync()
	}
}
