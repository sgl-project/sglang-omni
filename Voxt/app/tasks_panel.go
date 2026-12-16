package main

// The task panel: a task from its first word without the main window. A
// task shortcut opens the editor for recording and review. The selected
// task stays visible after Send. A folded panel shows a capsule with
// progress; questions and results can reopen it.
//
// The keyboard (the four rules of the design, tasks-ux.md 5.2):
//  1. The draft and a card the user clicked take the keyboard.
//  2. A card that opens by itself (a question, a request, an answer) does
//     not: the user types on in their app, and no key of theirs answers.
//  3. With a task that asks something, the task shortcut takes the
//     keyboard to the oldest one; pressed again there, it speaks to it.
//  4. Done with a card (words sent, a request answered, an answer
//     inserted), the panel gives the keyboard back to the app in front.
//
// The panel shows nothing while the Tasks page is in front (it shows the
// same), while the user records outside the task card and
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

// The panel's times (tasks-ux.md 5.4).
const (
	panelFoldAfterFirst = 1500 * time.Millisecond // the first step came: the card folds
	panelFoldIdle       = 4 * time.Second         // nothing came: it folds all the same
	panelEndFold        = 8 * time.Second         // an answer's card folds to its capsule
	panelEndDot         = 30 * time.Second        // and the capsule to a dot
	panelHoverOpen      = 300 * time.Millisecond
	panelHoverClose     = 600 * time.Millisecond
	panelRemind         = 2 * time.Minute // a request nobody answered: one notice
)

// taskPanel is the panel's state.
type taskPanel struct {
	selected bool   // The user chose a task over the normal conversation.
	open     bool   // a card; else the capsule
	draft    bool   // the card has the draft, for tasksModel.to
	current  string // the task the card shows; "": the draft of a new one
	keyed    bool   // it holds the keyboard
	pinned   bool   // the user opened it: it stays open until Esc, × or a click elsewhere
	hover    bool   // the pointer is over it
	seq      int    // numbers the timers: a newer state cancels an older one's
	// ids are the tasks of the panel, the oldest first: those spoken to
	// since Voxt started, until the user is done with them.
	ids []string
	// opened are the requests ("task/ask") that opened the card once;
	// first is when a turn's first sign of work came, ended when it was over.
	opened       map[string]bool
	first, ended map[string]time.Time
	question     int    // the question the number keys answer
	micSession   string // A click in the card keeps the original insertion target.
	win          taskPanelWindow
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
	if p.ended == nil {
		p.opened, p.first, p.ended = map[string]bool{}, map[string]time.Time{}, map[string]time.Time{}
	}
}

// panelSaid replaces the submitted draft. Only unpinned cards fold automatically.
func (a *app) panelSaid(item *taskItem) {
	p := &a.panel
	p.include(item.id)
	delete(p.first, item.id)
	delete(p.ended, item.id)
	// A second utterance can arrive while the first send is pending.
	keepDraft := p.draft && strings.TrimSpace(a.tasksUI.draft) != ""
	if !keepDraft && (p.draft || p.current == item.id) {
		p.draft, p.current, p.open, p.pinned, p.keyed = false, item.id, true, p.selected, false // rule 4
		a.panelFoldIn(panelFoldIdle, item.id)
	}
	a.syncTaskPanel()
}

// panelDrop takes a task off the panel; the Tasks page keeps it.
func (a *app) panelDrop(id string) {
	p := &a.panel
	p.ids = slices.DeleteFunc(p.ids, func(other string) bool { return other == id })
	if p.current == id {
		p.current, p.open, p.selected = "", false, false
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
// the card of the task it is for, or on its own. The words of a new task
// clear the tasks at rest away.
func (a *app) panelDraft() {
	p, to := &a.panel, a.tasks.to
	if to == "" && !a.prefs.Features.SessionsOn {
		p.ids = slices.DeleteFunc(p.ids, func(id string) bool { item := a.task(id); return item == nil || !item.snap.State.Busy() })
	} else if to != "" {
		p.include(to)
	}
	p.open, p.draft, p.pinned, p.keyed, p.current = true, true, true, true, to
	a.tasksUI.focusDraft = true
	p.seq++
	a.syncTaskPanel()
}

// panelFold is Esc or × on the card: it folds to the capsule, or leaves
// with a task at rest; a draft waits on the Tasks page, for the task it is
// for. The keyboard goes back.
func (a *app) panelFold() {
	if a.taskVoiceOnCard() {
		a.cancelSession()
		return
	}
	p := &a.panel
	p.selected = false
	defer a.overlaySync()
	p.open, p.pinned, p.keyed = false, false, false
	if p.draft {
		p.draft = false
		if strings.TrimSpace(a.tasksUI.draft) == "" {
			a.tasks.to = ""
		} else {
			a.showNotice(sessionNotice{text: i18n.T("Draft kept in Tasks"), info: true, hold: 2 * time.Second})
		}
	} else if item := a.task(p.current); item != nil && !item.snap.State.Busy() {
		a.panelDrop(item.id)
	}
	a.panelOpenNext()
	a.syncTaskPanel()
}

// panelAnswered: the user is done with what the card asked.
func (a *app) panelAnswered() {
	a.panel.pinned, a.panel.keyed, a.panel.question = false, false, 0 // rule 4
	a.syncTaskPanel()
}

// panelChanged opens or folds the panel for item's new state: a request
// opens its card once, without the keyboard (rule 2), and so does the end
// of a turn; never over the draft the user types in.
func (a *app) panelChanged(item *taskItem, old harness.Snapshot) {
	p, snap := &a.panel, item.snap
	if !slices.Contains(p.ids, item.id) {
		return
	}
	if len(snap.Asks) > 0 {
		if key := item.id + "/" + snap.Asks[0].ID; !p.opened[key] {
			p.opened[key] = true
			if !p.draft && (!p.selected || p.current == item.id) {
				p.current, p.open, p.question = item.id, true, 0
			}
			ask := snap.Asks[0].ID
			a.later(panelRemind, func() { a.panelRemind(item, ask) })
		}
	}
	_, begun := p.first[item.id]
	switch {
	case !snap.State.Busy() && old.State.Busy():
		p.ended[item.id] = a.now()
		if !p.draft && a.panelNeeds() == nil && (!p.selected || p.current == item.id) {
			p.current, p.open, p.pinned = item.id, true, p.selected
			a.panelFoldIn(panelEndFold, item.id)
		}
		a.later(panelEndDot, a.syncTaskPanel)
	case p.current != item.id || !p.open || p.pinned:
	case !begun && (len(snap.Steps) > 0 || len(snap.Todos) > 0 || len(snap.Said) > 0):
		p.first[item.id] = a.now()
		a.panelFoldIn(panelFoldAfterFirst, item.id)
	case snap.State.Busy() && len(snap.Asks) == 0 && len(old.Asks) > 0:
		a.panelFoldIn(panelFoldAfterFirst, item.id) // answered: back to its capsule
	}
	if a.prefs.Features.SessionsOn && !a.taskInFront() && old.State != snap.State && (a.box.open || a.ov.mode == ovAnswer) {
		a.overlaySync() // refresh the task's status on the visible conversation
	} else {
		a.syncTaskPanel()
	}
}

// panelFoldIn folds the card of task id to the capsule after d, unless
// the pointer is on it, the user opened it, or it waits for the user.
func (a *app) panelFoldIn(d time.Duration, id string) {
	a.panel.seq++
	seq := a.panel.seq
	a.later(d, func() {
		item := a.task(id)
		if seq != a.panel.seq || a.panel.current != id || a.panel.draft || a.panel.pinned || item == nil || item.snap.State == harness.Asking {
			return
		}
		if a.panel.hover {
			a.panelFoldIn(panelHoverClose, id)
			return
		}
		a.panel.open, a.panel.selected = false, false
		a.overlaySync()
	})
}

// panelRemind reminds the user once of a request nobody answered for a
// while: the capsule says so all along, but it is easy to miss.
func (a *app) panelRemind(item *taskItem, ask string) {
	open := func() bool {
		return slices.ContainsFunc(item.snap.Asks, func(other harness.Ask) bool { return other.ID == ask })
	}
	switch {
	case !open() || a.quitting:
	case a.panelRecording(): // a notice would take the recording's place
		a.later(panelHoverClose, func() { a.panelRemind(item, ask) })
	default:
		a.showNotice(sessionNotice{text: i18n.T("A task still needs you."), warn: true})
	}
}

// panelTaskKey is the task shortcut's press (rule 3): with a task that
// asks something, it takes the keyboard to it and reports true; again on
// that card, or with none, it reports false and the press speaks.
func (a *app) panelTaskKey() bool {
	p, next := &a.panel, a.panelNeeds()
	if next == nil || a.tasksWatched() || p.draft && strings.TrimSpace(a.tasksUI.draft) != "" || p.keyed && p.open && p.current == next.id && a.panelVisible() {
		return false
	}
	p.current, p.open, p.draft = next.id, true, false
	p.keyed, p.pinned, p.selected = true, true, true
	a.overlaySync()
	return true
}

func (a *app) panelShowTask(id string) {
	a.panel.current, a.panel.open = id, true
	a.syncTaskPanel()
}

// panelFocused: a click on the panel gave it the keyboard (rule 1), or
// one elsewhere took it.
func (a *app) panelFocused(on bool) {
	if on == a.panel.keyed {
		return
	}
	a.panel.keyed = on
	if on {
		a.panel.pinned = a.panel.open
	} else if a.panel.pinned && !a.panel.draft {
		a.panel.pinned = false // a click elsewhere: it folds once the pointer leaves
		if item := a.task(a.panel.current); item != nil && item.snap.State != harness.Asking {
			a.panelFoldIn(panelHoverClose, item.id)
		}
	}
	a.syncTaskPanel()
}

// panelHovered opens the capsule after a moment over it, and folds the
// card a moment after the pointer left, unless the user opened it.
func (a *app) panelHovered(on bool) {
	if pw := &a.panel.win; !on && pw.w != nil && pw.shown {
		// note (Xinhao Tan): the UI marks hover only when the pointer moves, so a face that changed or a window that resized under a still pointer reads as left.
		p, face := overlayCursor(), pw.frame
		on = p.X >= face.X+layout.Pad && p.X < face.X+face.Width-layout.Pad && p.Y >= face.Y+layout.Pad && p.Y < face.Y+face.Height-layout.Pad
	} else {
	}
	if on == a.panel.hover {
		return
	}
	a.panel.hover = on
	a.post(a.syncHotkeys) // r and c bind while the pointer is on an ended task's card
	a.panel.seq++
	seq := a.panel.seq
	if on && !a.panel.open {
		a.later(panelHoverOpen, func() {
			if seq == a.panel.seq && a.panel.hover && !a.panel.open && len(a.panelOrder()) > 0 {
				if a.task(a.panel.current) == nil {
					a.panel.current = a.panelOrder()[0].id
				}
				a.panel.open = true
				a.syncTaskPanel()
			}
		})
	}
	if !on && a.panel.open && !a.panel.pinned && !a.panel.draft {
		if item := a.task(a.panel.current); item != nil && item.snap.State != harness.Asking {
			a.panelFoldIn(max(panelHoverClose, panelEndFold-a.now().Sub(a.panel.ended[item.id])), item.id) // an answer's has its time first
		}
	}
}

// panelOrder is the panel's tasks as their tabs go: those that ask
// something, failed, at work, at rest.
func (a *app) panelOrder() []*taskItem {
	items := a.panelTasks()
	rank := func(item *taskItem) int {
		switch s := item.snap.State; {
		case s == harness.Asking:
			return 0
		case s == harness.Failed:
			return 1
		case s.Busy():
			return 2
		}
		return 3
	}
	slices.SortStableFunc(items, func(x, y *taskItem) int { return rank(x) - rank(y) })
	return items
}

func (a *app) panelOpenMain() {
	if a.taskVoiceOnCard() {
		return
	}
	a.panel.selected = false
	a.panel.open, a.panel.pinned, a.panel.draft, a.panel.keyed = false, false, false, false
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
	p.selected, p.open, p.draft, p.pinned, p.current = true, true, true, true, to
	p.seq++
	a.overlaySync()
}

// The task owns both recording and recognition. Other recordings keep their pill.
func (a *app) taskVoiceOnCard() bool {
	p := &a.panel
	return a.sess.Task && a.sess.State.Live() && a.prefs.Features.TasksOn && p.open && p.draft &&
		p.current == a.tasks.heardFor && p.current == a.tasks.to &&
		!a.tasksWatched() && (a.taskInFront() || !a.box.open && !a.answer.open)
}

func (a *app) taskMicrophone() {
	if a.taskVoiceOnCard() {
		a.stopSession()
		return
	}
	if !a.panelVisible() || !a.panel.draft || a.panel.current != a.tasks.to || a.tasks.sending || a.sess.State.Live() {
		return
	}
	// No target: clicking the microphone shouldn't read another app's selection.
	a.tasks.heardFor = a.tasks.to
	if id, _ := a.startSessionID(session.StartRequest{Kind: store.KindTranscribe, Task: true}); id != "" {
		a.panel.micSession = id
	}
}

func (a *app) panelRecording() bool { return a.hotkeyPhase() != hotkey.Idle }
