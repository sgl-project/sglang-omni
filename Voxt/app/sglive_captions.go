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
	if s.Mode == meeting.ModeSubtitles && s.State == meeting.StateAsking {
		a.cardSays(i18n.T("Captions stopped. Choose whether to save the recording on the meeting card."))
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
		} else {
			a.setMeetingOverlayCollapsed(true)
		}
		return
	}
	if action != "show" && action != "top" && action != "bottom" {
		return
	}
	if a.meetingActive() && !s.Presenting && !a.captionStarting {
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
