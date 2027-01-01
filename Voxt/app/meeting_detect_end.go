package main

// The end of a meeting Voxt records is the user's: nothing ends it by
// itself. A meeting app may keep the microphone after the meeting, or let
// go of it on mute, so neither says the meeting is over. When Voxt's
// capture has heard no sound for meetingQuietAsk, the card asks whether
// it is over; the recording goes on until the user answers.

import (
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/meeting"
)

// meetingQuietAsk is how long a meeting Voxt records hears no sound
// before the card asks whether it is over.
const meetingQuietAsk = 5 * time.Minute

// meetingRecorded is what the end question knows of the meeting Voxt
// records.
type meetingRecorded struct {
	// askedAt is how long it was quiet when the user answered Keep
	// recording; a sound starts over.
	askedAt time.Duration
	// quietAsk replaces meetingQuietAsk when not zero (tests).
	quietAsk time.Duration
}

// meetingRecords reports whether Voxt's meeting still records (paused
// too). Ended in Voxt, it is not over yet (its final pass runs, or it
// asks whether to keep it), but there is no end left to ask about.
func (a *app) meetingRecords() bool {
	switch a.meetSnap.State {
	case meeting.StateStarting, meeting.StateRecording, meeting.StatePaused:
		return a.meetMgr != nil
	}
	return false
}

// followRecordedMeeting runs when Voxt's meeting changed: once it has
// heard no sound for meetingQuietAsk, the card asks whether the meeting
// is over. A sound, or the meeting ended in Voxt, takes the question
// back.
func (a *app) followRecordedMeeting() {
	r, quiet := &a.recorded, a.meetSnap.Quiet
	if quiet < r.askedAt {
		r.askedAt = 0 // someone spoke
	}
	switch over := a.meetingRecords() && !a.meetingStopped() && quiet >= r.quiet(); {
	case over && a.meetOvUI.question == "":
		a.meetOvUI.menu, a.meetOvUI.question = meetingMenuNone, meetingAskQuiet
	case !over && a.meetOvUI.question == meetingAskQuiet:
		a.meetOvUI.question = ""
	}
}
