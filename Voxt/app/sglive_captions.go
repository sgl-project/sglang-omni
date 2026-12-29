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
	if action == "hide" {
		if a.captionStarting {
			a.captionCancel = true
			if s.State == meeting.StateStarting && s.Mode == meeting.ModeSubtitles && s.Presenting {
				a.requestMeetingFinish()
			}
			return
		}
		if !s.Presenting {
			return
		}
		if s.Mode == meeting.ModeSubtitles {
			a.requestMeetingFinish()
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
		if action == "show" && s.Mode == meeting.ModeSubtitles && a.meetingStopped() {
			a.keepMeetingRecording()
		}
		return
	}
	target, main := a.meetingTranslateTarget()
	req := meeting.StartRequest{Mode: meeting.ModeSubtitles, CaptionTarget: target, CaptionMain: main}
	a.captionStarting = true
	a.captionCancel = false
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
				a.showNotice(sessionNotice{text: meetingStartProblem(err), action: meetingStartAction(err)})
				return
			}
			if a.captionCancel && a.meetSnap.ID == id {
				a.requestMeetingFinish()
			}
		})
	})
}
