package main

import (
	"github.com/egoist/mygo"
	"github.com/egoist/mygo/transfer"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/meeting"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
)

func (a *app) copyLiveMeetingExport() {
	s := a.meetSnap
	segs := meeting.SegmentsForExport(s.Segments)
	_ = mygo.Clipboard.Write(transfer.TextData(meeting.ExportTxt(segs, nil)))
}

func (a *app) toggleMeetingTranslation(id string) {
	if a.meetMgr == nil || id == "" {
		return
	}
	a.meetOvUI.menu = meetingMenuNone
	target, main := a.meetingTranslateTarget()
	if a.meetSnap.Translate != "" {
		target, main = "", ""
	}
	_ = a.meetMgr.SetTranslate(id, target, main)
	a.syncMeetingOverlay()
}

// toggleMeetingCaptions switches the meeting card between the transcript
// and captions; captions need the meeting language model, so say so when it fails.
func (a *app) toggleMeetingCaptions(id string) {
	if a.meetMgr == nil || id == "" {
		return
	}
	a.meetOvUI.menu = meetingMenuNone
	target, main := a.meetingTranslateTarget()
	if a.meetSnap.Presenting {
		target, main = "", ""
	}
	if err := a.meetMgr.SetPresenting(id, target, main); err != nil {
		a.showNotice(sessionNotice{text: meetingStartProblem(err), action: actionMeeting})
	}
	a.syncMeetingOverlay()
}

// meetingTranslateTarget is the language live translation writes in:
// Settings → Meetings → Live translation, else Translate's (its target, or
// Chinese for an English speaker and English for the others), with main
// set so that, as in Translate, a line already in it goes into the main
// language instead.
func (a *app) meetingTranslateTarget() (target, main string) {
	if target := a.prefs.Features.Meeting.TranslateTarget; target != "" {
		return target, ""
	}
	return session.TranslateTarget(a.prefs, i18n.Locale(), ""), session.MainLanguage(a.prefs, i18n.Locale())
}
