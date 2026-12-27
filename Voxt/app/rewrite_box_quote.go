package main

// The Ask card stays above the other apps while the user selects text in
// them, and quotes what they select: a look at the app in front's selection
// every boxLookEvery, through Accessibility only. An app that shows nothing
// there (a terminal) is read with a ⌘C once the shortcut ends the question
// (session.Manager.StopIn), never while the user only selects.

import (
	"strings"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
)

const boxLookEvery = 400 * time.Millisecond

// boxQuotes says whether the card takes a selection now: it records its
// question, or waits for the next one.
func (a *app) boxQuotes() bool {
	if !a.box.open || !a.box.shown {
		return false
	}
	if a.sess.State.Live() {
		return a.sess.ID == a.box.session && a.sess.State == session.Recording
	}
	return a.boxIdle() || a.boxAnswered() && a.box.instruction == ""
}

// boxWatchSelection looks again and again while the card takes a selection.
func (a *app) boxWatchSelection() {
	if a.box.watching || !a.boxQuotes() {
		return
	}
	a.box.watching = true
	gen := a.boxGen
	a.later(boxLookEvery, func() {
		if gen != a.boxGen {
			return // another card, which looks on its own
		}
		a.box.watching = false
		a.boxLook()
		a.boxWatchSelection()
	})
}

func (a *app) boxLook() {
	front := a.front
	if !a.boxQuotes() || front.PID == 0 || isSelf(front) || a.host == nil || a.host.sup == nil || a.sess.State.Live() && a.sess.ReadingSelection {
		return
	}
	noSettle, gen := 0, a.boxGen
	helperCall(a, proto.MethodTextSelection, proto.SelectionParams{CaretSettleMS: &noSettle, PID: front.PID}, time.Second, func(res proto.SelectionResult, err error) {
		if err == nil && gen == a.boxGen {
			a.boxQuote(front, res.Text, res.Via)
		}
	})
}

// boxQuote quotes text, selected in app, unless it is what was found last:
// one the user took out of the card stays out while it is still selected.
func (a *app) boxQuote(app proto.App, text, via string) {
	if strings.TrimSpace(text) == "" || text == a.box.looked || !a.boxQuotes() {
		return
	}
	if text != a.boxSelection() {
		if a.sess.State.Live() {
			if !a.mgr.Quote(a.sess.ID, text, via) {
				return
			}
		} else {
			a.box.selection = text
		}
		a.box.source, a.box.selectionSuppressed = app, false
	}
	a.box.looked = text
	a.boxSync()
}
