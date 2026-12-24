package main

// The task panel: a task from its first word without the main window. A
// task shortcut opens the editor for recording and review. A selected
// card stays open after Send.
// A capsule shows progress when folded. Questions can reopen the card.
//
// Keyboard focus:
//  1. The draft and a card the user clicked take the keyboard.
//  2. A card that opens by itself for a question or approval does
//     not: the user types on in their app, and no key of theirs answers.
//  3. The shortcut stays with the visible task. Its first press on a
//     pending request focuses the controls without answering it.
//  4. Done with a card (folded, a request answered, an answer
//     inserted), the panel gives the keyboard back to the app in front.
//
// The Tasks page hides the panel unless a row opened it. It also hides
// while the user records outside the task card and
// while an answer card or the Rewrite card is open.

import (
	"slices"
	"strings"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/harness"
	"github.com/sgl-project/sglang-omni/Voxt/internal/hotkey"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/overlay/layout"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

const panelRemind = 2 * time.Minute

// taskPanel is the panel's state.
type taskPanel struct {
	fromList bool   // The user opened a conversation from the Tasks page.
	selected bool   // The user chose a task over the normal conversation.
	open     bool   // a card; else the capsule
	draft    bool   // the card has the draft, for tasksModel.to
	current  string // the task the card shows; "": the draft of a new one
	keyed    bool   // it holds the keyboard
	hover    bool   // the pointer is over it
	// ids are the tasks of the panel, the oldest first: those spoken to
	// since Voxt started, until the user is done with them.
	ids        []string
	opened     map[string]bool // presence prevents reopening, true permits one reminder
	question   int             // the question the number keys answer
	voiceTabs  []string
	voiceTurn  time.Time
	voiceState harness.State
	micSession string // Speech from the card keeps the original insertion target.
	win        taskPanelWindow
	result     taskResultNotice
}

func (p *taskPanel) overList() bool {
	return p.fromList && p.selected && p.open
}

// panelTasks are the panel's tasks that are still there, the oldest first.
func (a *app) panelTasks() []*taskItem {
	var items []*taskItem
	for _, id := range a.panel.ids {
		if item := a.task(id); item != nil {
			items = append(items, item)
		}
	}
	return items
}

func (p *taskPanel) include(id string) {
	if !slices.Contains(p.ids, id) {
		p.ids = append(p.ids, id)
	}
	if p.opened == nil {
		p.opened = map[string]bool{}
	}
}

// Keep a selected card open so Stop stays within reach.
func (a *app) panelSaid(item *taskItem) {
	p := &a.panel
	p.include(item.id)
	// A second utterance can arrive while the first send is pending.
	keepDraft := p.draft && ((strings.TrimSpace(a.tasksUI.draft) != "" || a.tasks.selection.files != nil) || a.taskVoiceOnCard())
	if !keepDraft && (p.draft || p.current == item.id) {
		p.draft, p.current = false, item.id
		if p.open && p.selected {
			a.syncTaskPanel()
			return
		}
		a.panelFold()
		return
	}
	a.syncTaskPanel()
}

// panelDrop takes a task off the panel; the Tasks page keeps it.
func (a *app) panelDrop(id string) {
	a.silenceAnswer()
	p := &a.panel
	p.ids = slices.DeleteFunc(p.ids, func(other string) bool { return other == id })
	if p.current == id {
		p.fromList = false
		p.current, p.open, p.selected, p.draft = "", false, false, false
		a.panelOpenNext()
		a.overlaySync()
	}
	a.syncTaskPanel()
}

// panelNeeds is the oldest task that asks the user something.
func (a *app) panelNeeds() *taskItem {
	for _, item := range a.panelTasks() {
		if item.snap.State == harness.Asking {
			return item
		}
	}
	return nil
}

// panelOpenNext opens the card of a task that asks something, if one does.
func (a *app) panelOpenNext() {
	if next := a.panelNeeds(); next != nil {
		a.panel.current, a.panel.open = next.id, true
	}
}

// panelDraft shows the draft in the panel, with the keyboard (rule 1): in
// the card of the task it is for, or on its own.
func (a *app) panelDraft() {
	p, to := &a.panel, a.tasks.to
	if to != "" {
		p.include(to)
	}
	p.open, p.draft, p.keyed, p.current = true, true, true, to
	a.tasksUI.focusDraft = true
	a.syncTaskPanel()
}

// The folded panel has one target for its label, click and voice shortcut.
// Keep the tab order intact and never switch an open card here.
func (a *app) syncCapsule() {
	p := &a.panel
	if p.open {
		if item := a.task(p.current); item != nil {
			item.unseen = false
		}
		return
	}
	if a.tasksUI.draft != "" || a.tasks.selection.files != nil {
		p.current = a.tasks.to
		return
	}
	// Don't retarget under the pointer or before a new send's first snapshot.
	if current := a.task(p.current); current != nil && (p.hover || current.snap.State == "") {
		return
	}
	var best *taskItem
	priority := 0
	for _, item := range a.panelTasks() {
		rank := 0
		switch {
		case item.snap.State == harness.Asking:
			rank = 4
		case item.unseen && item.snap.State == harness.Failed:
			rank = 3
		case item.unseen:
			rank = 2
		case item.snap.State.Busy():
			rank = 1
		}
		prefer := item.id == p.current
		if item.unseen && best != nil {
			prefer = item.snap.Ended.After(best.snap.Ended)
		}
		if best == nil || rank > priority || rank == priority && prefer {
			best, priority = item, rank
		}
	}
	if best != nil {
		p.current = best.id
	}
}

// Resizing during the click frame stretches the old capsule over the card.
// A request can open a different card before the queued click runs.
func (a *app) toggleTaskPanelAfterFrame() {
	if a.taskVoiceOnCard() {
		a.cancelSession()
		return
	}
	p := &a.panel
	id, open, draft := p.current, p.open, p.draft
	a.post(func() {
		if p.current != id || p.open != open || p.draft != draft || a.taskVoiceOnCard() || !a.panelVisible() {
			return
		}
		if open {
			a.panelFold()
		} else {
			a.reopenTaskPanel()
		}
	})
}

func (a *app) panelFold() {
	if a.taskVoiceOnCard() {
		a.cancelSession()
		return
	}
	p := &a.panel
	// Folding an unanswered request acknowledges the notice, not the action.
	if item := a.task(p.current); p.open && item != nil && len(item.snap.Asks) > 0 {
		key := item.id + "/" + item.snap.Asks[0].ID
		if p.opened[key] {
			p.opened[key] = false
		}
	}
	if p.fromList {
		if p.draft && a.tasks.to != "" {
			a.collapseTaskDraft()
		}
		if a.win != nil {
			a.win.Invalidate()
		}
	}
	p.fromList = false
	p.selected, p.open, p.keyed, p.hover = false, false, false, false
	if p.draft {
		p.draft = false
		a.clearEmptyTaskDraft()
		if a.tasksUI.draft == "" && a.tasks.selection.files == nil {
			a.tasks.to = ""
		} else {
			a.leaveTaskDraft()
			a.showNotice(sessionNotice{text: i18n.T("Draft kept in Tasks"), info: true, hold: 2 * time.Second})
		}
	}
	a.overlaySync()
}

func (a *app) reopenTaskPanel() {
	if a.tasks.sending || a.sess.State.Live() {
		return
	}
	if id := a.panel.current; a.task(id) != nil {
		a.panelShowTask(id)
	} else if a.tasksUI.draft != "" || a.tasks.selection.files != nil {
		a.panel.selected = true
		a.panelDraft()
	} else if items := a.panelTasks(); len(items) > 0 {
		a.panelShowTask(items[0].id)
	}
}

func (a *app) newPanelTask() {
	if a.tasks.sending || a.sess.State.Live() {
		return
	}
	if a.tasks.newDraft != nil {
		a.reviewNewTask()
	} else if a.tasks.to != "" {
		if !a.parkTaskDraft() {
			return
		}
		a.showTaskDraft(waitingTaskDraft{})
		a.tasks.to, a.tasks.problem = "", nil
	}
	a.panel.selected = true
	a.panelDraft()
}

// panelAnswered: the user is done with what the card asked.
func (a *app) panelAnswered() {
	a.panel.keyed, a.panel.question = false, 0 // rule 4
	a.syncTaskPanel()
}

// Only a new request for user input can reopen a folded card.
func (a *app) panelChanged(item *taskItem, old harness.Snapshot) {
	p, snap := &a.panel, item.snap
	if !slices.Contains(p.ids, item.id) {
		return
	}
	if old.State != snap.State || !old.Started.Equal(snap.Started) {
		item.unseen = snap.State == harness.Waiting || snap.State == harness.Failed
		if item.unseen && !a.prefs.Features.TaskCapsule && !a.tasksWatched() && !(p.open && p.current == item.id && a.panelVisible()) {
			a.addTaskResult(item)
		}
	}
	if len(snap.Asks) > 0 {
		key := item.id + "/" + snap.Asks[0].ID
		if _, seen := p.opened[key]; !seen {
			p.opened[key] = true
			if !p.draft && (a.tasksUI.draft == "" && a.tasks.selection.files == nil) && (!p.open || p.current == item.id) {
				p.current, p.open, p.question, p.keyed = item.id, true, 0, false
			}
			ask := snap.Asks[0].ID
			a.later(panelRemind, func() { a.panelRemind(item, ask) })
		}
	}
	if a.prefs.Features.SessionsOn && !a.taskInFront() && old.State != snap.State && (a.box.open || a.ov.mode == ovAnswer) {
		a.overlaySync() // refresh the task's status on the visible conversation
	} else {
		a.syncTaskPanel()
	}
}

// panelRemind reminds the user once of a request nobody answered for a
// while: the capsule says so all along, but it is easy to miss.
func (a *app) panelRemind(item *taskItem, ask string) {
	p := &a.panel
	key := item.id + "/" + ask
	if a.quitting || !p.opened[key] || a.task(item.id) != item || item.snap.State != harness.Asking ||
		len(item.snap.Asks) == 0 || item.snap.Asks[0].ID != ask {
		return
	}
	if a.panelRecording() {
		a.later(time.Second, func() { a.panelRemind(item, ask) })
		return
	}
	p.opened[key] = false
	// Do not interrupt someone already answering, or replace an active notice.
	if (p.open && p.current == item.id && p.keyed) || a.notice != nil {
		return
	}
	a.showNotice(sessionNotice{text: i18n.T("A task still needs you."), warn: true})
}

// Focus a request on the selected task without switching conversations.
func (a *app) panelTaskKey() bool {
	p := &a.panel
	if a.tasksWatched() || p.draft || a.tasks.sending || (strings.TrimSpace(a.tasksUI.draft) != "" || a.tasks.selection.files != nil) {
		return false
	}
	next := a.task(p.current)
	if next == nil || !a.panelVisible() {
		next = a.panelNeeds()
	}
	if next == nil || next.snap.State != harness.Asking || p.keyed && p.open && p.current == next.id && a.panelVisible() {
		return false
	}
	p.current, p.open, p.keyed, p.selected = next.id, true, true, true
	a.overlaySync()
	return true
}

// panelFocused: a click on the panel gave it the keyboard (rule 1), or
// one elsewhere took it.
func (a *app) panelFocused(on bool) {
	if on == a.panel.keyed {
		return
	}
	a.panel.keyed = on
	a.syncTaskPanel()
}

// Keep the capsule target and its shortcuts together until the pointer leaves.
func (a *app) panelHovered(on bool) {
	if pw := &a.panel.win; !on && pw.w != nil && pw.shown {
		// note (Xinhao Tan): the UI marks hover only when the pointer moves, so a face that changed or a window that resized under a still pointer reads as left.
		p, face := overlayCursor(), pw.frame
		on = p.X >= face.X+layout.Pad && p.X < face.X+face.Width-layout.Pad && p.Y >= face.Y+layout.Pad && p.Y < face.Y+face.Height-layout.Pad
	}
	if on == a.panel.hover {
		return
	}
	a.panel.hover = on
	if !on && !a.panel.open {
		a.post(a.syncTaskPanel)
	}
	a.post(a.syncHotkeys) // r and c bind while the pointer is on an ended task's card
}

func (a *app) panelOpenMain() {
	if a.taskVoiceOnCard() {
		return
	}
	a.panel.fromList, a.panel.selected = false, false
	a.panel.open, a.panel.draft, a.panel.keyed = false, false, false
	if id := a.panel.current; id != "" {
		a.tasksUI.query = ""
		a.tasksUI.sent = nil
		a.tasksUI.shown = len(a.tasks.items)
		a.tasksUI.reveal = id
	}
	a.showMainWindow()
	a.navigate(tasksPath)
	a.overlaySync()
}

// Show the editor as soon as the shortcut starts recording. Keep focus
// in the source app until recognition has captured the selection.
func (a *app) panelListen() {
	to := a.tasks.heardFor
	if a.tasksWatched() || a.tasks.sending || a.answer.inserting ||
		(a.tasks.to != to && (a.tasks.to != "" || a.tasksUI.draft != "")) {
		return
	}
	if to != "" {
		item := a.task(to)
		if item == nil || len(item.snap.Asks) > 0 || !a.switchTaskDraft(to) {
			return
		}
		a.panel.include(to)
	}
	a.tasks.to = to
	p := &a.panel
	p.selected, p.open, p.draft, p.current = true, true, true, to
	a.overlaySync()
}

// The task owns both recording and recognition. Other recordings keep their pill.
func (a *app) taskVoiceOnCard() bool {
	p := &a.panel
	return a.sess.Task && a.sess.State.Live() && a.prefs.Features.TasksOn && p.open && p.draft &&
		p.current == a.tasks.heardFor && p.current == a.tasks.to &&
		!a.tasksWatched() && (a.taskInFront() || !a.box.open && !a.answer.open)
}

// Dictation belongs to a task only while its chosen card owns the keyboard.
// A hover, an automatic approval card or a different editor must not capture it.
func (a *app) focusedTaskSpeech() bool {
	p := &a.panel
	if !p.keyed || !a.taskInFront() || !a.panelVisible() || a.tasks.sending || a.renaming || a.answer.inserting || a.sess.State.Live() {
		return false
	}
	item := a.task(p.current)
	if item == nil || item.inserting || item.sending || len(item.snap.Asks) > 0 || item.snap.State == harness.Asking || item.snap.State == harness.Stopping {
		return false
	}
	if edit := item.currentMail(); edit != nil && edit.editing {
		return false
	}
	return a.taskListening() == item.id && (a.tasks.to == item.id || a.tasks.to == "" && a.tasksUI.draft == "" && a.tasks.selection.files == nil)
}

func (a *app) taskMicrophone() {
	if a.taskVoiceOnCard() {
		a.stopSession()
		return
	}
	if !a.panelVisible() || a.tasks.sending || a.sess.State.Live() {
		return
	}
	a.recordTaskCard("")
}

func (a *app) recordTaskCard(hold string) {
	if !a.panel.draft {
		a.talkToTask(a.panel.current)
	}
	if !a.panel.draft || a.panel.current != a.tasks.to {
		return
	}
	// No target: clicking the microphone shouldn't read another app's selection.
	a.tasks.heardFor = a.tasks.to
	if id, _ := a.startSessionID(session.StartRequest{Kind: store.KindTranscribe, Task: true, HoldBinding: hold}); id != "" {
		a.panel.selected = true // Speaking on an auto-opened card selects it, just like typing.
		a.panel.micSession = id
		a.panel.voiceTabs = nil
		if item := a.voiceCommandTarget(); item != nil {
			a.panel.voiceTurn = item.snap.Started
			a.panel.voiceState = item.snap.State
			a.captureTaskVoiceTabs()
		}
	}
}

func (a *app) panelRecording() bool { return a.hotkeyPhase() != hotkey.Idle }

// Local commands use only the transcript captured by the task card. A
// cleanup model's rewrite must never trigger a task action.
func (a *app) taskVoiceCommand(s session.Snapshot) bool {
	p := &a.panel
	if s.ID == "" || s.ID != p.micSession || len(p.voiceTabs) == 0 {
		return false
	}
	defer func() { p.voiceTabs = nil }()
	if s.Selection != "" || s.Raw == "" || s.Problem != nil {
		return false
	}
	item := a.voiceCommandTarget()
	if item == nil || !item.snap.Started.Equal(p.voiceTurn) {
		return false
	}
	// A turn can fail or stop during transcription without changing Started.
	// A command recorded before that outcome cannot authorize a retry.
	if item.snap.State != p.voiceState && taskVoiceAction(s.Raw) != "" {
		return false
	}
	return a.taskVoiceSwitch(item.id, s.Raw) || a.controlTaskByVoice(s.Raw, item.id)
}

// Check both at capture and on recognition. An open draft is content, not a command.
func (a *app) voiceCommandTarget() *taskItem {
	p := &a.panel
	if !p.keyed || !p.draft || !a.taskInFront() || p.current != a.tasks.heardFor || a.tasks.to != p.current {
		return nil
	}
	if a.tasks.sending || a.tasksUI.draft != "" || a.tasks.selection != (taskSelection{}) {
		return nil
	}
	item := a.task(p.current)
	if item == nil || item.sending || item.inserting || len(item.snap.Asks) > 0 || item.currentMail() != nil {
		return nil
	}
	return item
}
