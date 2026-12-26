package main

// A composing answer can continue after the user starts another feature or
// switches conversation slots. A detached answer finishes into history and
// never claims the current panel again. A manually parked slot can still
// show its own answer when the user switches back.

import (
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// answerBackgroundable says whether the live session can finish in the
// background: a Rewrite's or Translate's answer streaming into the card.
// The earlier states need the session's place (the microphone, the
// recognition the pill waits on), and Transcribe's clean-up drops the
// rest of what was said when its place goes.
func (a *app) answerBackgroundable() bool {
	s := a.sess
	return s.State == session.Composing && s.Card && !s.Try &&
		(s.Kind == store.KindRewrite || s.Kind == store.KindTranslate)
}

// backgroundAnswer moves the streaming answer's session to the
// background. The card is not touched: a fresh answer keeps streaming
// into it from the backgrounded snapshots (bgSess), exactly as it did
// from the live session's, and its end opens the finished card as any
// session's would. It reports whether the session backgrounded.
func (a *app) backgroundAnswer() bool {
	s := a.sess
	if !a.answerBackgroundable() || !a.mgr.Background(s.ID) {
		return false
	}
	a.detachAnswer()
	a.bgID, a.bgSess, a.bgSlot = s.ID, s, a.slot
	return true
}

// detachAnswer lets the old request finish without reopening its card.
func (a *app) detachAnswer() {
	if a.bgID == "" {
		return
	}
	if a.detachedAnswers == nil {
		a.detachedAnswers = make(map[string]bool)
	}
	a.detachedAnswers[a.bgID] = true
	if a.sess.ID == a.bgID {
		a.sess = session.Snapshot{State: session.Idle, Rev: a.sess.Rev}
	}
	a.bgID, a.bgSess, a.bgSlot = "", session.Snapshot{}, 0
}

// bgVisible says whether the backgrounded answer belongs to the current
// session: only then does it drive the visible card or take the
// cancel shortcut (#4005).
func (a *app) bgVisible() bool { return a.bgID != "" && a.bgSlot == a.slot }

// backgroundChanged is sessionChanged for the backgrounded answer: its
// snapshots update only its card; its end is any session's end (the
// finished card, the history).
func (a *app) backgroundChanged(s session.Snapshot) {
	if s.Rev <= a.bgSess.Rev {
		return
	}
	was := a.bgSess
	a.bgSess = s
	if s.State.Ended() && !was.State.Ended() {
		// bgID stays set through sessionEnded: its openAnswer is the
		// answer's own card, not another session's.
		a.sessionEnded(s)
		a.bgID = ""
		a.syncHotkeys() // the answer no longer runs: the shortcuts settle
	}
	a.overlaySync()
}

// cardSnapshot is the session snapshot the answer card reads: the
// backgrounded answer's while it belongs to this session, else the current
// session's.
func (a *app) cardSnapshot() session.Snapshot {
	if a.bgVisible() {
		return a.bgSess
	}
	return a.sess
}

// cancelCardSession cancels the session the card belongs to: this
// session's backgrounded answer, or the live follow-up or redo. Another
// session's answer keeps streaming (#4005).
func (a *app) cancelCardSession() {
	if a.mgr == nil {
		return
	}
	if a.bgVisible() {
		a.mgr.Cancel(a.bgID)
		return
	}
	a.cancelSession()
}
