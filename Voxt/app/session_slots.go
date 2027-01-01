package main

// The sessions of the multi-session prototype (#4005): a list the user
// adds to and deletes from on the card's session row (overlay_session_row.go),
// or walks with the next-session shortcut. Rewrite, Translate and
// Transcribe run in the current session. Each session keeps its own
// answer card (and the card waiting under it, #4013) with its
// conversation; switching back restores them, so a covered Rewrite
// result is never lost. An answer still streaming when the user switches
// finishes in the background in its own session (wall 116): its card
// waits there until the session comes back. With Settings → Experimental's
// Sessions switch off there is one session and everything behaves as
// before.

import (
	"fmt"
	"slices"
	"strconv"
	"strings"
	"time"
	"unicode"

	"github.com/egoist/mygo"
	"github.com/sgl-project/sglang-omni/Voxt/internal/core"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// parkedSlot is a session: its id, which never changes (its number on
// the card is its place in the list), its title, and its cards while
// another session is current.
type parkedSlot struct {
	id    int
	title string
	// name is the title the user gave it: it shows instead of title, and
	// nothing replaces it.
	name string
	// titled is the instruction a language model is asked a title for
	// ("" once it answered): only that title's answer may replace it.
	titled        string
	answer, under answerCard
	followUp      string
	draft         askDraft
	// sent is the turn being answered when this tab was parked. The composer
	// keeps only the next turn, so it must be restored separately.
	sent *boxTurn
	// conv is the conversation of the card it last closed: switching
	// back, or a restart, rebuilds that card from History (wall 164).
	conv string
}

// sessions is the session list; there is always one.
func (a *app) sessions() []parkedSlot {
	if len(a.slots) == 0 {
		a.slots = []parkedSlot{{id: a.slot}}
	}
	return a.slots
}

// slotIndex is the place of session id in the list, -1 once deleted.
func (a *app) slotIndex(id int) int {
	return slices.IndexFunc(a.sessions(), func(p parkedSlot) bool { return p.id == id })
}

// A temporary result can also sit under a streaming answer. Neither a
// switch nor a restart should bring it back as the session's own card.
func (a *app) cardsForSlot() (answerCard, answerCard) {
	under := a.under
	if under.temporary {
		under = answerCard{}
	}
	if a.answer.temporary {
		return under, answerCard{}
	}
	return a.answer, under
}

// switchSlot parks the current session's cards and restores session
// id's. While a session records or works it does nothing; a streaming
// answer finishes in the background in its own session. An open Rewrite
// box belongs to the session being left: it closes, as it does for
// another feature's session, and its recording ends with it; its
// answered card parks with the session, except with keepBox (a new tab
// of the open box), which keeps the window and only parks its content.
// A session without a card shows the empty card, so that the session row
// stays in reach.
func (a *app) switchSlot(id int, keepBox bool) {
	n := a.slotIndex(id)
	if id == a.slot || n < 0 || a.answer.inserting {
		return // an insert pastes: its callback must find its card in place
	}
	wasBox, boxTarget := a.box.open, a.box.target
	if a.box.open && a.sess.State.Live() && a.sess.ID == a.boxSessionID() && !a.answerBackgroundable() {
		a.closeBox() // which cancels its session
		a.sess = session.Snapshot{State: session.Idle, Rev: a.sess.Rev}
	}
	if a.sess.State.Live() {
		// Only a streaming answer can keep going meanwhile; anything
		// earlier needs the session's place (session_background.go).
		if !a.answerBackgroundable() || !a.backgroundAnswer() {
			return
		}
		// No new session starts here (startSessionID starts one right
		// after backgrounding, which covers this): the manager's
		// foreground snapshot stays the backgrounded session's until
		// then, so the app must not read it as live.
		a.sess = session.Snapshot{State: session.Idle, Rev: a.sess.Rev}
	}
	if a.box.open {
		if keepBox {
			a.rememberAskDraft()
			a.cancelBoxDictation()
		} else {
			a.closeBox()
		}
	}
	from := &a.slots[a.slotIndex(a.slot)]
	if from.answer.open && a.answer.open && !a.under.open {
		a.under = from.answer // the card that waited here since the restart, never shown
	}
	if a.answer.open || !from.answer.open {
		from.answer, from.under = a.cardsForSlot()
		from.followUp = a.followUp
	}
	to := &a.slots[n]
	// Only the active session owns the shared Ask editor and its restart draft.
	from.sent = a.box.sent
	from.draft, a.askDraft, to.draft = a.askDraft, to.draft, askDraft{}
	a.slot = id
	a.persistAskDraft()
	a.answer, a.under, a.followUp = to.answer, to.under, to.followUp
	to.answer, to.under, to.followUp = answerCard{}, answerCard{}, ""
	a.notice, a.renaming = nil, false
	a.resurface()
	a.emptyCard = a.prefs.Features.SessionsOn && !a.answer.open && !a.bgVisible()
	if keepBox {
		target := boxTarget
		if a.answer.open {
			target = a.answer.target
		} else if a.bgVisible() {
			target = a.bgSess.Target
		}
		a.boxInKeepWindow(target) // a new session goes on in the same box window
		a.box.sent = to.sent
	} else {
		a.boxForAnswer()
		if wasBox && !a.answer.open && !a.bgVisible() {
			a.boxIn(boxTarget) // a new session goes on in the Rewrite card
		}
	}
	if !a.answer.open && !a.bgVisible() {
		a.restoreAnswer(to.conv) // its card was closed: History still has it
	}
	// What each side of the switch held: a session that came back
	// without its card left nothing else to go on.
	a.logs.Append(core.LogEntry{Time: time.Now(), Level: core.SeverityDebug, Source: sessionSource, Message: fmt.Sprintf(
		"session %d → %d: left %s, shows %s, Rewrite card open %v idle %v",
		from.id, id, cardLog(from.answer), cardLog(a.answer), a.box.open, a.boxIdle())})
	a.buildTrayMenu()
	a.syncHotkeys()
	a.overlaySync()
}

// cardLog describes a session's card for the log, without its text.
func cardLog(c answerCard) string {
	if !c.open {
		return "no card"
	}
	return fmt.Sprintf("a %s card of %d turns", c.kind, len(c.turns))
}

// switchSession is the user's own switch to session id (a session on
// the card, a session shortcut): it counts in Settings' use counts.
func (a *app) switchSession(id int) {
	if a.taskInFront() || a.panel.open && a.panelVisible() {
		if a.sess.State.Live() || a.slotIndex(id) < 0 {
			return
		}
		a.panel.selected = false
		if id == a.slot {
			a.showSession(id)
			a.overlaySync()
			return
		}
	}
	from := a.slot
	a.switchSlot(id, false)
	if a.slot == from {
		return
	}
	back := a.answer.open
	a.updateSettings(func(s *settings.Settings) {
		s.Setup.SessionSwitchTotal++
		if back {
			s.Setup.SessionReturns++
		}
	})
}

// newSession adds an empty session at the end of the list and switches
// to it (the session row's "+").
func (a *app) newSession() {
	if a.taskVoiceOnCard() {
		return
	}
	a.sessions()
	a.slotSeq++
	a.slots = append(a.slots, parkedSlot{id: a.slotSeq})
	if a.switchSession(a.slotSeq); a.slot != a.slotSeq {
		a.slots = a.slots[:len(a.slots)-1] // a recording or a paste holds the session
	}
}

// freshSession gives a new Rewrite conversation a session of its own when
// the current one has been used (wall 144): each Rewrite shortcut press
// is a new session, titled after its own instruction, and the last one
// keeps its card. A new session from an open box is a new tab of that
// window (keepBox), and the box's running session is never "still new".
// It is not the user's switch: the use counts stay. undo, nil when
// nothing changed, goes back and drops the new session, for a start that
// fails.
func (a *app) freshSession() (undo func()) {
	n := a.slotIndex(a.slot)
	if !a.prefs.Features.SessionsOn || n < 0 {
		return nil
	}
	if p := a.slots[n]; p.title == "" && p.name == "" && p.conv == "" && !a.answer.open && a.boxSessionID() == "" {
		return nil // still new: the conversation starts here
	}
	prev, keepBox := a.slot, a.box.open
	a.slotSeq++
	id := a.slotSeq
	a.slots = append(a.slots, parkedSlot{id: id})
	if a.switchSlot(id, keepBox); a.slot != id {
		a.slots = a.slots[:len(a.slots)-1] // a recording or a paste holds the session
		return nil
	}
	return func() {
		if a.slot != id {
			return
		}
		if a.switchSlot(prev, keepBox); a.slot == prev {
			a.slots = slices.DeleteFunc(a.slots, func(p parkedSlot) bool { return p.id == id })
		}
	}
}

// deleteSession removes session id with its cards (the session row's
// "×"). The current one leaves for its neighbour, the last one for a new
// empty session; an answer of its own still streaming is cancelled. It
// is not a switch of the user's: the use counts stay.
func (a *app) deleteSession(id int) {
	n := a.slotIndex(id)
	if n < 0 {
		return
	}
	if id == a.slot {
		last := len(a.slots) == 1
		if last {
			a.slotSeq++
			a.slots = append(a.slots, parkedSlot{id: a.slotSeq})
		}
		next := n + 1
		if next == len(a.slots) {
			next = n - 1
		}
		if a.switchSlot(a.slots[next].id, false); a.slot == id {
			if last {
				a.slots = a.slots[:1]
			}
			return // a recording or a paste holds the session
		}
	}
	if a.bgID != "" && a.bgSlot == id && a.mgr != nil {
		a.mgr.Cancel(a.bgID) // its end finds no session, and leaves no card (parkAnswer)
	}
	a.slots = slices.Delete(a.slots, n, n+1)
	a.renaming = false
	a.buildTrayMenu()
	a.overlaySync()
}

// sessionChips is the card's session row: nothing with sessions off,
// one chip per session otherwise, the only one too. The other sessions'
// titles are cut to sessionShortMax; the chip's tooltip has the whole one.
func (a *app) sessionChips() []sessionChipViewState {
	if !a.prefs.Features.SessionsOn {
		return nil
	}
	list := a.sessions() // one session too: the row's "+" adds the next
	chips := make([]sessionChipViewState, len(list))
	// Keep the selected chip the same width when switching to a task.
	hasTaskTabs := a.prefs.Features.TasksOn && (len(a.panel.ids) > 0 || a.panel.draft || a.tasks.newDraft != nil)
	for i, p := range list {
		chip := sessionChipViewState{ID: p.id, Title: cmpOr(p.name, p.title), Current: p.id == a.slot, Renaming: a.renaming && p.id == a.renameID}
		if chip.Renaming {
			chip.Title = p.title // the field's placeholder: what an empty name gives
		}
		most := sessionShortMax
		if chip.Current && !hasTaskTabs {
			most = sessionTitleMax // a name the user typed can be longer
		}
		if short := cutTitle(chip.Title, most); !chip.Renaming && short != chip.Title {
			chip.Title, chip.Full = short, chip.Title
		}
		chips[i] = chip
	}
	return chips
}

// sessionNumber is the current session's number on the recording pill:
// 0 with sessions off, one session only, or a run outside the sessions.
func (a *app) sessionNumber() int {
	if !a.prefs.Features.SessionsOn || len(a.sessions()) < 2 || !a.inSession(a.sess.Kind) {
		return 0
	}
	return a.slotIndex(a.slot) + 1
}

// inSession says whether a run of kind belongs to the current session:
// only a feature that opens a card does (wall 159). A card such a run
// still needs (Translate's over text it cannot replace) is outside the
// sessions: it does not title or keep one (wall 177). Rewrite always opens
// its card; Transcribe and Translate with their card off just type. With
// nothing running (kind "") the session row's number stands.
func (a *app) inSession(kind store.Kind) bool {
	return kind == "" || kind == store.KindRewrite || a.prefs.Features.ShowsCard(string(kind))
}

// sessionsMenu lists the sessions for the menu bar menu:
// "1 Title", the current one checked. Choosing one shows it.
func (a *app) sessionsMenu(act func(func()) func(*mygo.MenuItem, *mygo.Window)) []*mygo.MenuItem {
	if !a.prefs.Features.SessionsOn {
		return nil
	}
	items := []*mygo.MenuItem{{Label: i18n.T("Sessions"), Disabled: true}}
	for i, p := range a.sessions() {
		id := p.id
		label := strconv.Itoa(i+1) + " " + cmpOr(cmpOr(p.name, p.title), i18n.T("New session"))
		items = append(items, &mygo.MenuItem{Label: label, Type: mygo.MenuItemCheckbox, Checked: id == a.slot, Click: act(func() { a.showSession(id) })})
	}
	items = append(items,
		&mygo.MenuItem{Label: i18n.T("New session"), Click: act(a.newSession)},
		&mygo.MenuItem{Label: i18n.T("Rename session"), Click: act(a.renameCurrentSession)})
	if len(a.slots) > 1 {
		items = append(items, &mygo.MenuItem{Label: i18n.T("Clear all sessions…"), Click: act(a.askClearSessions)})
	}
	return items
}

// sessionTitleMax is how many characters of a title the current
// session's chip shows, sessionShortMax the other sessions' chips.
const sessionTitleMax, sessionShortMax = 18, 8

// sessionTitle is text as a chip's title: one line, cut short.
func sessionTitle(text string) string {
	return cutTitle(strings.Join(strings.Fields(text), " "), sessionTitleMax)
}

// cutTitle cuts text to most columns: a wide (CJK) character takes two.
func cutTitle(text string, most int) string {
	columns := 0
	for i, r := range text {
		if columns += runeColumns(r); columns > most {
			return strings.TrimSpace(text[:i]) + "…"
		}
	}
	return text
}

func runeColumns(r rune) int {
	if unicode.In(r, unicode.Han, unicode.Hiragana, unicode.Katakana, unicode.Hangul) || r >= 0x3000 && r <= 0x303f || r >= 0xff00 && r <= 0xffef {
		return 2
	}
	return 1
}

// titleSession names the session an ended session ran in after its
// first instruction: what the user said or typed, else the text they
// selected. The head of it shows at once; a language model's summary
// replaces it when one answers (session_title.go).
func (a *app) titleSession(s session.Snapshot) {
	id := a.slot
	if s.ID == a.bgID {
		id = a.bgSlot
	}
	n := a.slotIndex(id)
	text := strings.TrimSpace(cmpOr(cmpOr(strings.TrimSpace(s.Raw), strings.TrimSpace(s.Typed)), s.Selection))
	if !a.prefs.Features.SessionsOn || !a.inSession(s.Kind) || besideGuestKind(s.Kind) && a.box.open || n < 0 || a.slots[n].title != "" || text == "" {
		return
	}
	a.slots[n].title, a.slots[n].titled = sessionTitle(text), text
	a.askSessionTitle(id, text)
}

// parkAnswer gives an ended backgrounded answer its card in its own
// session while another one is current (#4005): the card, with its
// conversation, waits there until the session comes back. A redo of the
// session's card replaces its answer there; another open card of the
// session waits under the new one, as setAside would hold it. A session
// deleted meanwhile gets nothing.
func (a *app) parkAnswer(s session.Snapshot) {
	n := a.slotIndex(a.bgSlot)
	if n < 0 {
		return
	}
	p := &a.slots[n]
	answer, under, followUp := a.answer, a.under, a.followUp
	a.answer, a.under, a.followUp = p.answer, p.under, p.followUp
	switch {
	case a.answer.open && a.answer.redo == s.ID:
		a.endRedo(s)
	default:
		if a.answer.open && a.followUp == "" {
			a.setAside(false)
		}
		a.openAnswer(s)
	}
	p.answer, p.under, p.followUp = a.answer, a.under, a.followUp
	a.answer, a.under, a.followUp = answer, under, followUp
}

// boxForAnswer shows a restored Rewrite answer in the Rewrite card, the
// one card its conversation had (wall 122): the answer card would trade
// the input for Continue.
func (a *app) boxForAnswer() {
	if a.box.open || !a.answer.open || a.answer.kind != store.KindRewrite || a.sess.State.Live() {
		return
	}
	a.boxIn(a.answer.target)
}

// boxIn opens the Rewrite card for target with nothing running: an
// answer restored in it, or a new session's first instruction to come.
func (a *app) boxIn(target proto.App) {
	a.box = rewriteBox{open: true, shown: true, target: target, focusText: true}
	unread := a.restoreAskDraft()
	a.boxShare.reset()
	a.boxSync()
	a.boxTake(unread)
}

// boxInKeepWindow is boxIn for a tab of an already open box: it resets the
// box for the switched tab's card and draft without closing or recreating
// its window.
func (a *app) boxInKeepWindow(target proto.App) {
	b := a.box
	ui := b.ui
	ui.segmentText = nil
	a.box = rewriteBox{open: true, shown: true, target: target, focusText: true, win: b.win, winShown: b.winShown, panel: b.panel, style: b.style, area: b.area, frame: b.frame, front: b.front, looked: b.looked, ui: ui, last: b.last}
	a.endBoxLife()
	unread := a.restoreAskDraft()
	a.boxShare.reset()
	a.boxSync()
	a.boxTake(unread)
}
