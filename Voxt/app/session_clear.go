package main

import (
	"github.com/egoist/mygo"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
)

var clearSessionsDialog = mygo.Dialog.Message

func (a *app) sessionsBusy() bool {
	return a.sess.State.Live() || a.bgID != "" || a.answer.inserting || a.boxPending > 0 || a.boxSendQueued
}

// The menu and both cards share the same confirmation. A floating card
// can be the only visible window, so the dialog has no parent.
func (a *app) askClearSessions() {
	if a.clearingSessions || !a.prefs.Features.SessionsOn || len(a.slots) < 2 {
		return
	}
	if a.sessionsBusy() {
		a.showNotice(sessionNotice{warn: true, over: true, text: i18n.T("Wait for the current task to finish before clearing sessions.")})
		return
	}
	options := mygo.MessageOptions{
		Type: mygo.MessageWarning, Title: "Voxt",
		Message: i18n.T("Clear all %d sessions?", len(a.slots)),
		Detail:  i18n.T("Unsent drafts will be lost. Saved history will be kept."),
		Buttons: []string{i18n.T("Cancel"), i18n.T("Clear all sessions")},
	}
	a.clearingSessions = true
	slot, seq, count := a.slot, a.slotSeq, len(a.slots)
	rev, box := a.sess.Rev, a.boxGen
	draft, images := a.boxTextContent(), len(a.box.images)
	a.async(func() {
		result, err := clearSessionsDialog(options)
		a.post(func() {
			a.clearingSessions = false
			if err != nil || result.Button != 1 {
				return
			}
			// A shortcut can still start work while the dialog is open.
			if !a.prefs.Features.SessionsOn || a.sessionsBusy() || a.slot != slot || a.slotSeq != seq || len(a.slots) != count ||
				a.sess.Rev != rev || a.boxGen != box || a.boxTextContent() != draft || len(a.box.images) != images {
				return
			}
			a.restoreSeq++ // ignore any pending history read for the old slot
			if a.box.open {
				a.dropBox()
			}
			a.askDraft = askDraft{}
			a.persistAskDraft()
			a.slotSeq++
			a.slot = a.slotSeq
			a.answer, a.under, a.followUp = answerCard{}, answerCard{}, ""
			a.emptyCard, a.notice = false, nil
			a.endSessions()
		})
	})
}
