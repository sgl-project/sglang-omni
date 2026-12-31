package main

import (
	"strings"

	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
)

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
		if a.boxAnswered() {
			a.boxKeep() // the answer is in the card, which takes the next follow-up
		} else {
			a.dropBox() // inserted, or nothing to show
		}
	case s.State == session.Failed, unsent:
		// Nothing of the box's is dropped: it comes back with the
		// error (none when the stop square withdrew it), the text and
		// the pictures kept, the instruction ready for Enter. A model
		// failure replaces an informational skip notice.
		a.box.failed = !unsent
		if !unsent && (a.box.err == "" || s.Problem != nil && s.Problem.Code == session.ProblemLLM) {
			a.box.err, _, _ = sessionProblemText(s.Problem)
		}
		if s.Spoken != "" {
			a.box.instruction = s.Spoken
		} else if s.Raw != "" {
			a.box.instruction = s.Raw
			if strings.HasPrefix(s.Raw, a.box.held) {
				a.box.held = "" // Raw has it too (StartRequest.Said)
			}
		}
		if s.Selection != "" {
			a.box.selection = s.Selection
		}
		a.box.shown = true
		a.boxTakeNextPictures()
	case a.box.held != "": // cancelled while saying more: what was said before stays
		a.box.shown = true
	default: // cancelled: as Esc always did; a follow-up's leaves the answer
		if a.boxAnswered() {
			a.boxKeep()
		} else {
			a.rememberAskDraft()
			a.dropBox()
		}
	}
	if interrupted && a.box.open {
		a.boxInterrupted(unsent)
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
