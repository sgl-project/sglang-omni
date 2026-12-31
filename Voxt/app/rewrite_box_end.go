package main

import (
	"cmp"
	"errors"
	"strings"

	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/llm"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
)

// boxProblemText is why a send failed. When the service refused what was
// sent (too long, too many pictures), only its own words say what to change.
func boxProblemText(p *session.Problem) string {
	var refused *llm.Error
	if p != nil && p.Code == session.ProblemLLM && errors.As(p.Err, &refused) {
		detail := refused.Params["detail"]
		switch {
		case refused.Code == llm.CodeNoImages:
			return i18n.T("This model cannot see pictures. Choose another model in Settings.")
		case refused.Code == llm.CodeNetwork:
			return i18n.T("Could not reach the selected model. Check your network and try again.")
		case detail != "" && refused.Code == llm.CodeContextLength:
			return i18n.T("The model cannot take this much (%s). Remove some and send again.", strings.TrimRight(detail, ". "))
		case refused.Code == llm.CodeContextLength:
			return i18n.T("The model cannot take this much. Remove some and send again.")
		case detail != "" && (refused.Code == llm.CodeBadRequest || refused.Code == llm.CodeRateLimited):
			return i18n.T("The model did not take this: %s", detail)
		}
	}
	text, _, _ := sessionProblemText(p)
	return text
}

// boxEnded takes the end of one of the box's sessions (sessionEnded).
//
// A voice session that heard nothing (too short, or no speech) leaves the
// box open, its text box focused, for the instruction to be typed; it
// reports that, and its notice is not shown: the box says it.
func (a *app) boxEnded(s session.Snapshot) (quiet bool) {
	quiet = s.ID == a.box.session && !a.boxAnswered() && s.Problem != nil &&
		(s.Problem.HeardNothing() || s.Problem.Code == session.ProblemTooShort)
	switch s.ID {
	case a.box.session:
		a.box.session = ""
	case a.box.sending:
		a.box.sending = ""
	default:
		return false
	}
	// Note (Jiaxin Deng): after the guard, as another session, a dictation
	// say, can end between the user's Send and the end of the answer it stops.
	unsent := s.ID != "" && s.ID == a.box.unsent && s.State == session.Cancelled
	interrupted := a.box.interrupting && (unsent || s.State == session.Done)
	a.box.unsent, a.box.interrupting = "", false
	more := a.box.sayMore
	a.box.sayMore = false
	switch {
	case s.Held:
		a.box.held, a.box.shown, a.box.quiet = s.Raw, true, s.Raw == ""
		if s.Selection != "" {
			a.box.selection = s.Selection
		}
	case quiet:
		a.box.shown, a.box.focusText, a.box.quiet = true, true, true
	case s.State == session.Done:
		if a.box.sent == nil && s.Result != "" { // answered before it was seen to write
			a.boxTakeTurn()
			a.box.held = ""
		}
		if a.boxAnswered() || a.guestOverRewrite() {
			a.boxKeep() // the answer is in the card (or waiting under a dictation's card), which takes the next follow-up
		} else {
			a.rememberAskDraft()
			a.dropBox() // inserted, or nothing to show
		}
	case s.State == session.Failed, unsent:
		// Nothing of the box's is dropped: the turn comes back with the
		// error (none when the stop square withdrew it), the instruction
		// ready for Enter. A model failure replaces an informational skip
		// notice.
		a.box.failed = !unsent
		if !unsent && (a.box.err == "" || s.Problem != nil && s.Problem.Code == session.ProblemLLM) {
			a.box.err = boxProblemText(s.Problem)
		}
		if s.Selection != "" {
			a.box.selection = s.Selection
		}
		a.box.shown = true
		if a.boxEndedTurn(s); interrupted { // it goes on with what is typed now
			a.boxJoinNext(cmp.Or(s.Spoken, s.Raw, a.box.instruction))
		} else {
			a.boxRestoreTurn()
		}
	case a.box.held != "": // cancelled with speech waiting: the card stays, for it and the turn
		a.box.shown = true
		a.boxEndedTurn(s)
		a.boxRestoreTurn()
		a.boxKeptSpeech()
	case a.boxAnswered():
		a.boxKeep() // cancelled, as Esc always did: a follow-up's leaves the answer
	default:
		if a.box.sent != nil {
			a.boxEndedTurn(s)
			a.boxRestoreTurn()
		} else {
			a.box.instruction = "" // what was being said is what the user cancelled
		}
		a.rememberAskDraft()
		a.dropBox()
	}
	if interrupted && a.box.open {
		a.boxSendLater()
	}
	if a.box.open && (s.Held || quiet) {
		gen := a.boxGen
		switch send := a.boxShare.takeSend(); { // the session's end is dealt with first
		case send:
			a.post(func() {
				if a.box.open && a.boxGen == gen {
					a.boxSendNow()
				}
			})
		case more:
			a.post(func() {
				if a.box.open && a.boxGen == gen && a.box.held != "" && !a.sess.State.Live() {
					a.boxSayMore("")
				}
			})
		}
	}
	a.boxSync()
	return quiet
}
