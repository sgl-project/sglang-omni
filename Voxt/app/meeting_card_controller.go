package main

// What the meeting card does: its mode and language, which the next meeting
// starts with, its questions, and where the meeting went once it ended.

import (
	"cmp"
	"time"

	"github.com/egoist/mygo"
	"github.com/sgl-project/sglang-omni/Voxt/internal/core"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/meeting"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

// cardNoticeTime is how long the overlay says what the card just did.
const cardNoticeTime = 4 * time.Second

// cardSays says msg over the screen: the main window, which shows toasts, may be closed.
func (a *app) cardSays(msg string) {
	a.showNotice(sessionNotice{text: msg, info: true, hold: cardNoticeTime})
}

// saveMeetingTranslate keeps whether a Meeting's lines are translated.
func (a *app) saveMeetingTranslate(on bool) {
	a.updateSettings(func(s *settings.Settings) {
		m := &s.Features.Meeting
		m.TranslateLines = on
		if m.Mode == string(meetingModeTranslate) {
			m.Mode = string(meeting.ModeMeeting)
		}
	})
}

// meetingSetModeID switches the meeting to the mode menu's pick, and keeps
// it for the next one started by hand. Meeting's lines are translated as last chosen for it.
func (a *app) meetingSetModeID(id string) {
	a.meetOvUI.menu = meetingMenuNone
	s, mode := a.meetSnap, meeting.Mode(id)
	if a.meetMgr == nil || s.ID == "" || mode == s.Mode {
		a.syncMeetingOverlay()
		return
	}
	if s.Mode == meeting.ModeMeeting {
		on := s.Translate != ""
		a.meetTranslated = &on
	}
	// Captions start translated, and Meeting's lines are as last chosen. The
	// settings do not tell "off" from "never chosen": until meetTranslated is
	// known, translated captions stay translated.
	translate := mode == meeting.ModeCaptions || s.Translate != "" || a.meetingTranslates()
	if mode == meeting.ModeMeeting && a.meetTranslated != nil {
		translate = *a.meetTranslated
	}
	a.meetingSwitch(s, mode, translate, func() {
		a.updateSettings(func(s *settings.Settings) { s.Features.Meeting.Mode = string(mode) })
		if mode == meeting.ModeMeeting {
			a.saveMeetingTranslate(translate)
		}
		switch meeting.ModeRecording {
		case mode:
			a.cardSays(i18n.T("Only your microphone is recorded from now on"))
		case s.Mode:
			a.cardSays(i18n.T("Recording you and the other apps from now on"))
		}
	})
	if a.prefs.Features.Meeting.Collapsed {
		a.setMeetingOverlayCollapsed(false)
	}
}

// meetingSwitch changes what the meeting s records and shows, and the
// language its lines go into; done runs once it did.
func (a *app) meetingSwitch(s meeting.Snapshot, mode meeting.Mode, translate bool, done func()) {
	target, main := a.meetingTranslateTarget()
	if mode == meeting.ModeRecording || !translate {
		target, main = "", ""
	}
	// The language first: subtitles open with the last line in it.
	if err := a.meetMgr.SetTranslate(s.ID, target, main); err != nil {
		a.meetAction = &meetingActionError{err: err, mode: mode}
		a.meetingLog(core.SeverityWarning, "mode: "+err.Error())
		a.syncMeetingOverlay()
		return
	}
	a.meetingSetMode(mode, func(err error) {
		if err == nil {
			done()
			return
		}
		_, main := a.automaticMeetingTarget()
		if !s.AutomaticTarget {
			main = ""
		}
		if err := a.meetMgr.SetTranslate(s.ID, s.Translate, main); err != nil {
			a.meetingLog(core.SeverityWarning, "mode: "+err.Error())
		}
	})
}

// meetingSetTargetID translates each line into code, "" for none, from now
// on and in the next meetings; meetingTargetAuto follows Translate's target.
func (a *app) meetingSetTargetID(code string) {
	a.meetOvUI.menu = meetingMenuNone
	s := a.meetSnap
	if a.meetMgr == nil || s.ID == "" {
		return
	}
	main := ""
	switch code {
	case "":
	case meetingTargetAuto:
		a.updateSettings(func(current *settings.Settings) { current.Features.Meeting.TranslateTarget = "" })
		code, main = a.automaticMeetingTarget()
	default:
		a.updateSettings(func(current *settings.Settings) { current.Features.Meeting.TranslateTarget = code })
	}
	if err := a.meetMgr.SetTranslate(s.ID, code, main); err != nil {
		a.showNotice(sessionNotice{text: meetingStartProblem(err), action: actionMeeting})
	} else if s.Mode == meeting.ModeMeeting {
		on := code != ""
		a.meetTranslated = &on
		a.saveMeetingTranslate(on)
	}
	a.syncMeetingOverlay()
}

func (a *app) chooseMeetingMore(id string) {
	a.meetOvUI.menu = meetingMenuNone
	switch id {
	case "only-translation":
		a.updateSettings(func(s *settings.Settings) {
			s.Features.Meeting.OnlyTranslation = !s.Features.Meeting.OnlyTranslation
		})
	case "move":
		a.setMeetingCaptionsTop(!a.prefs.Features.Meeting.CaptionsTop)
		return
	case "fold":
		a.setMeetingOverlayCollapsed(true)
		return
	case "copy":
		a.copyLiveMeetingExport()
		a.cardSays(i18n.T("Copied the transcript so far"))
	case "context":
		meetingID := a.meetSnap.ID
		a.showMainWindow()
		a.openMeetingDetail(meetingID)
		a.mvUI.context.edit(meetingID)
	case "dictionary":
		a.openMeetingDictionary()
	case "discard":
		a.meetOvUI.question = meetingAskDiscard
	}
	a.syncMeetingOverlay()
}

// allowMeetingSystemAudio opens the pane where macOS lets Voxt hear other apps.
func (a *app) allowMeetingSystemAudio() {
	a.openPrivacy(browserServices{}, privacyAudioCapture)
}

type browserServices struct{}

func (browserServices) OpenURL(url string) { _ = mygo.Shell.OpenExternal(url) }

func (a *app) answerMeetingCard(question string, yes bool) {
	if question == meetingAskKeep {
		if yes {
			a.meetingSave()
		} else {
			a.meetingDiscard()
		}
		return
	}
	a.meetOvUI.question = ""
	switch {
	case !yes && question == meetingAskQuiet:
		a.recorded.askedAt = a.meetSnap.Quiet
	case yes && question == meetingAskDiscard:
		a.meetingDiscard()
	case yes:
		a.requestMeetingFinish()
	}
	a.syncMeetingOverlay()
}

// callAppName is the app the call is in, as the user knows it; "" while no
// meeting app that Voxt knows uses the microphone.
func (a *app) callAppName() string {
	for key, app := range a.callApps {
		if a.detect.Recording(key) {
			return meetingAppNameFor(i18n.CurrentTranslator(), app)
		}
	}
	return ""
}

// afterMeeting shows the end of the meeting s on the card: its summary being
// written, then where it is.
func (a *app) afterMeeting(s meeting.Snapshot) {
	if a.savedNotice == s.ID {
		return
	}
	a.savedNotice = s.ID
	s.State = meeting.StateDone
	// Saved only once the final pass is done (followAfterMeeting): the
	// recording is still being transcribed again until then.
	a.meetOvAfter = meetingAfter{snap: s, seq: a.meetOvAfter.seq + 1}
}

// followAfterMeeting says the meeting is saved once it is filed and its summary written.
func (a *app) followAfterMeeting(id string) {
	after := &a.meetOvAfter
	if after.snap.ID != id || after.saved || a.meetSnap.ID == id && a.meetSnap.State == meeting.StateFinishing {
		return
	}
	if _, writing := a.meetSummarizing(id); writing {
		return // Config.Updated runs once it is done
	}
	a.meetingCardSaved()
	a.syncMeetingOverlay()
}

func (a *app) meetingCardSaved() {
	after := &a.meetOvAfter
	after.saved = true
	seq := after.seq
	a.later(meetingSavedFor, func() {
		if a.meetOvAfter.seq == seq {
			a.closeMeetingCard()
		}
	})
}

// meetingCardUnfinished keeps the card up when the ended meeting's final pass
// stopped, so it does not look saved: it offers Continue processing.
func (a *app) meetingCardUnfinished() {
	a.meetOvAfter.unfinished = true
	a.syncMeetingOverlay()
}

// continueUnfinishedMeeting runs the stopped pass again. The card shows it
// again from the start (afterMeeting) once the meeting is finishing.
func (a *app) continueUnfinishedMeeting() {
	id := a.meetOvAfter.snap.ID
	a.closeMeetingCard()
	if id == "" {
		return
	}
	a.savedNotice = "" // its card comes back for the pass
	a.continueMeeting(id)
}

func (a *app) closeMeetingCard() {
	a.meetOvAfter.closed = true
	a.syncMeetingOverlay()
}

func (a *app) openSavedMeeting() {
	id := a.meetStop.id
	if id == "" { // the card of one that can still go on stays
		id = a.meetOvAfter.snap.ID
		a.closeMeetingCard()
	}
	a.showMainWindow()
	a.openMeetingDetail(id)
}

// quiet is how long nobody spoke when the card asks whether the meeting
// is over: meetingQuietAsk, and as long again after Continue recording.
func (r *meetingRecorded) quiet() time.Duration {
	return r.askedAt + cmp.Or(r.quietAsk, meetingQuietAsk)
}
