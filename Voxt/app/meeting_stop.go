package main

// Stopping a meeting: it is saved at once, without a question, and for
// meetingResumeFor the card offers to go on with it. Until then it is only
// paused, so the same meeting and recording go on, without the gap; then
// it ends, and its summary is written.

import (
	"context"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/meeting"
)

// meetingResumeFor is how long a stopped meeting can go on.
const meetingResumeFor = 5 * time.Second

const meetingStopRetry = 100 * time.Millisecond

// meetingStop is the meeting the user stopped, while it can still go on.
type meetingStop struct {
	id      string // "": none
	seq     int
	expired bool   // the resume window closed while the tracks were stopping
	ready   bool   // its tracks have stopped
	next    func() // what to do with it once they have
}

// requestMeetingFinish stops the meeting, wherever that was pressed. One
// that heard hardly anything, or that history does not keep, ends at once
// and asks. A start that hangs has nothing to keep.
func (a *app) requestMeetingFinish() {
	a.meetOvUI.menu, a.meetOvUI.question = meetingMenuNone, ""
	switch s := a.meetSnap; {
	case a.meetStop.id != "":
	case a.meetOvPending != "": // a pause or resume is under way: after it
		a.later(meetingStopRetry, a.requestMeetingFinish)
	case s.State == meeting.StateStarting:
		a.meetingFinish()
	case s.State != meeting.StateRecording && s.State != meeting.StatePaused:
	case a.meetMgr == nil || a.meetMgr.AsksAtEnd():
		a.meetingFinish()
	default:
		a.stopMeeting(s.ID)
	}
	a.syncMeetingOverlay()
}

func (a *app) stopMeeting(id string) {
	seq := a.meetStop.seq + 1
	a.meetStop = meetingStop{id: id, seq: seq}
	a.async(func() {
		err := a.meetMgr.Pause(context.Background(), id)
		a.post(func() {
			if a.meetStop.seq != seq || a.meetStop.id == "" {
				return
			}
			if err != nil && a.meetSnap.State != meeting.StatePaused { // it was paused already
				a.endStoppedMeeting()
				return
			}
			a.meetStop.ready = true
			if a.meetStop.next != nil {
				a.meetStop.next()
			}
		})
	})
	a.later(meetingResumeFor, func() {
		if a.meetStop.seq == seq {
			a.meetStop.expired = true
			a.afterMeetingStop(a.endStoppedMeeting)
		}
	})
}

// afterMeetingStop runs next once the stopped meeting's tracks have
// stopped; the first of the user's Continue recording and the time's end wins.
func (a *app) afterMeetingStop(next func()) {
	if a.meetStop.id == "" || a.meetStop.next != nil {
		return
	}
	a.meetStop.next = next
	if a.meetStop.ready {
		next()
	}
}

func (a *app) endStoppedMeeting() {
	a.meetStop.id, a.meetStop.next = "", nil
	a.meetingFinish()
}

// keepMeetingRecording goes on with the meeting just stopped.
func (a *app) keepMeetingRecording() {
	id := a.meetStop.id
	if id == "" || a.meetStop.next != nil {
		return
	}
	a.meetOvPending = meeting.StateRecording // shown at once
	a.afterMeetingStop(func() {
		a.meetStop.id, a.meetStop.next = "", nil
		a.async(func() {
			err := a.meetMgr.Resume(context.Background(), id)
			a.post(func() {
				a.meetOvPending = ""
				a.syncMeetingOverlay()
				if err != nil {
					a.meetingFailed("pause", i18n.T("Could not pause or resume the meeting: %v", err), err)
				}
			})
		})
	})
	a.syncMeetingOverlay()
}

// meetingStopped reports whether the meeting shows as saved, with Continue recording.
func (a *app) meetingStopped() bool {
	return a.meetStop.id != "" && a.meetStop.id == a.meetSnap.ID && a.meetOvPending != meeting.StateRecording
}
