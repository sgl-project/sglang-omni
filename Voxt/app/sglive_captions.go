package main

import (
	"context"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/meeting"
)

// The native bar sends an explicit request. Use only the system track: the
// microphone belongs to the bar, not to the video being captioned.
func (a *app) sgliveCaptions(start int, action string) {
	if start != a.bar.start || a.bar.view.Phase != sgliveOpen || a.meetMgr == nil {
		return
	}
	s := a.meetSnap
	if action != "hide" && action != "show" && action != "top" && action != "bottom" {
		return
	}
	if s.State == meeting.StateAsking {
		a.cardSays(i18n.T("Captions stopped. Choose whether to save the recording on the meeting card."))
		return
	}
	if s.State == meeting.StateFinishing {
		a.captionAfterFinish = nil
		if action != "hide" {
			if s.Mode != meeting.ModeSubtitles {
				a.cardSays(i18n.T("The meeting is finishing. Ask for captions again when it ends."))
				return
			}
			request := &captionRequest{s.ID, start, action}
			a.captionAfterFinish = request
			a.cardSays(i18n.T("Waiting for the previous captions to finish saving."))
			a.later(meetingResumeFor, func() {
				if a.captionAfterFinish == request {
					a.captionAfterFinish = nil
					if start == a.bar.start && a.bar.view.Phase == sgliveOpen {
						a.cardSays(i18n.T("The meeting is finishing. Ask for captions again when it ends."))
					}
				}
			})
		}
		return
	}
	if pending := a.captionSwitch; pending != nil && pending.id == s.ID {
		pending.start, pending.action = start, action
		return
	}
	if action == "hide" {
		if a.captionStarting {
			a.captionCancel = true
			a.cancelCaptionStart(s)
			return
		}
		if !s.Presenting {
			return
		}
		if s.Mode == meeting.ModeSubtitles {
			// A show queued before Pause completed must not restart capture
			// after a later hide. Keep the original stop deadline.
			if a.meetStop.id != "" && a.meetStop.id == s.ID && a.meetOvPending == meeting.StateRecording && !a.meetStop.ready {
				a.meetStop.next, a.meetOvPending = nil, ""
				if a.meetStop.expired {
					a.afterMeetingStop(a.endStoppedMeeting)
				}
			}
			a.hideSystemCaptions()
		} else if s.Mode == meeting.ModeCaptions {
			a.switchMeetingCaptions(start, action)
		}
		return
	}
	restore := s.ID != "" && s.ID == a.hiddenMeetingCaptions && s.Mode == meeting.ModeMeeting
	if a.meetingActive() && !s.Presenting && !a.captionStarting && !restore {
		a.cardSays(i18n.T("A recording is already in progress. Switch to captions on the meeting card."))
		return
	}
	if action != "show" {
		a.setMeetingCaptionsTop(action == "top")
	}
	if a.prefs.Features.Meeting.Collapsed {
		a.setMeetingOverlayCollapsed(false)
	}
	if a.captionStarting {
		a.captionCancel = false
		return
	}
	if a.meetingActive() {
		if restore {
			a.switchMeetingCaptions(start, action)
			return
		}
		if s.Mode == meeting.ModeSubtitles && a.meetingStopped() {
			a.keepMeetingRecording()
		}
		return
	}
	target, main := a.meetingTranslateTarget()
	req := meeting.StartRequest{Mode: meeting.ModeSubtitles, CaptionTarget: target, CaptionMain: main}
	a.captionStarting = true
	a.captionCancel, a.captionAborted = false, false
	a.async(func() {
		ctx, cancel := context.WithTimeout(context.Background(), 2*time.Minute)
		defer cancel()
		id, err := a.meetMgr.Start(ctx, req)
		a.post(func() {
			a.captionStarting = false
			if err != nil {
				if a.captionCancel {
					return
				}
				// A newer show cannot revive the cancelled model context.
				// Wait for Start to release the old capture before retrying.
				if a.captionAborted {
					a.sgliveCaptions(start, "show")
					return
				}
				a.showNotice(sessionNotice{text: meetingStartProblem(err), action: meetingStartAction(err)})
				return
			}
			if a.captionCancel && a.meetSnap.ID == id {
				a.hideSystemCaptions()
			}
		})
	})
}

func (a *app) cancelCaptionStart(s meeting.Snapshot) {
	if !a.captionAborted && s.State == meeting.StateStarting && s.Mode == meeting.ModeSubtitles && s.Presenting {
		a.captionAborted = a.meetMgr.CancelSubtitleStart(s.ID)
	}
}

// Leave even short recordings resumable before Finish asks about saving.
func (a *app) hideSystemCaptions() {
	s := a.meetSnap
	if a.meetStop.id == "" && a.meetOvPending == "" && (s.State == meeting.StateRecording || s.State == meeting.StatePaused) {
		a.stopMeeting(s.ID)
		a.syncMeetingOverlay()
		return
	}
	a.requestMeetingFinish()
}

type captionRequest struct {
	id     string
	start  int
	action string
}

// Never carry permission to start capture through a save decision or another meeting.
func (a *app) continueCaptionRequest(s meeting.Snapshot) {
	request := a.captionAfterFinish
	if request == nil || s.ID == request.id && s.State == meeting.StateFinishing {
		return
	}
	a.captionAfterFinish = nil
	if s.State == meeting.StateIdle || s.ID == request.id && (s.State == meeting.StateDone || s.State == meeting.StateAsking) {
		a.sgliveCaptions(request.start, request.action)
	}
}

// Switch only the current meeting's presentation, leaving the saved card
// defaults and the meeting's existing audio sources alone.
func (a *app) switchMeetingCaptions(start int, action string) {
	request := &captionRequest{a.meetSnap.ID, start, action}
	a.captionSwitch = request
	show := action != "hide"
	a.async(func() {
		err := a.meetMgr.SetMeetingCaptions(request.id, show)
		a.post(func() {
			if a.captionSwitch != request {
				return
			}
			a.captionSwitch = nil
			if a.meetSnap.ID != request.id {
				return
			}
			if err != nil {
				a.cardSays(i18n.T("Could not switch captions. Check the meeting card."))
				return
			}
			if !show {
				a.hiddenMeetingCaptions = request.id
			}
			if request.action != action {
				a.sgliveCaptions(request.start, request.action)
			}
		})
	})
}
