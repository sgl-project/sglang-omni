package main

import (
	"testing"

	"github.com/egoist/mygo"
	"github.com/sgl-project/sglang-omni/Voxt/internal/meeting"
)

const meetingWords = "let us begin the weekly meeting now"

// stoppableMeeting records a meeting that heard enough to be kept.
func stoppableMeeting(t *testing.T) *sessionApp {
	t.Helper()
	s := meetingOfWords(t, meetingWords)
	s.startMeeting()
	s.pump("the meeting", func() bool { return s.meetSnap.State == meeting.StateRecording && !s.meetMgr.AsksAtEnd() })
	return s
}

// Stopping saves at once, with no question, and Continue recording goes on with
// the same meeting; without it the meeting ends once the time is up.
func TestMeetingStopSavesAtOnce(t *testing.T) {
	s := stoppableMeeting(t)
	id := s.meetSnap.ID
	s.requestMeetingFinish()
	v := s.meetOvView
	if !v.Saved || !v.CanKeepRecording || v.Question != nil || v.Note != "" || v.Controls || v.Dot != meetingDotOff {
		t.Fatalf("stopped: %+v", v)
	}
	s.pump("its tracks' stop", func() bool { return s.meetSnap.State == meeting.StatePaused })
	s.meetingShortcut() // pressed again: nothing more
	if !s.meetOvView.Saved || !s.meetingStopped() {
		t.Fatalf("pressed twice: %+v", s.meetOvView)
	}
	s.keepMeetingRecording()
	if v := s.meetOvView; v.Saved || v.Dot != meetingDotLive || !v.Controls {
		t.Fatalf("Continue recording: %+v", v)
	}
	s.pump("the recording", func() bool { return s.meetSnap.State == meeting.StateRecording && s.meetOvPending == "" })
	if rows := meetingRows(t, s); len(rows) != 1 || rows[0].ID != id || s.meetSnap.ID != id {
		t.Fatalf("went on in %q: %+v", s.meetSnap.ID, rows)
	}

	s.requestMeetingFinish()
	s.afterMeetingStop(s.endStoppedMeeting) // the time is up, before the tracks stopped
	s.keepMeetingRecording()                // too late
	s.pump("its end", func() bool { return !s.meetingActive() })
	if rows := meetingRows(t, s); len(rows) != 1 || rows[0].ID != id || rows[0].EndedAt.IsZero() {
		t.Fatalf("ended: %+v", rows)
	}
	if v := s.meetOvView; !v.Saved || v.CanKeepRecording {
		t.Fatalf("after its end: %+v", v)
	}
}

// Continue recording pressed before the tracks stopped waits for them.
func TestMeetingGoesOnBeforeItStopped(t *testing.T) {
	s := stoppableMeeting(t)
	s.requestMeetingFinish()
	s.keepMeetingRecording()
	if s.meetOvView.Saved || s.meetOvView.Paused {
		t.Fatalf("at once: %+v", s.meetOvView)
	}
	s.pump("the recording", func() bool { return s.meetStop.id == "" && s.meetOvPending == "" })
	if s.meetSnap.State != meeting.StateRecording || len(s.toasts) != 0 {
		t.Fatalf("state %s, toasts %q", s.meetSnap.State, s.toasts)
	}
	s.meetingDiscard()
	s.pump("discarded", func() bool { return s.meetSnap.State == meeting.StateIdle })
}

// The time to go on ends by itself; one that heard a word asks, as before.
func TestMeetingStopEnds(t *testing.T) {
	s := stoppableMeeting(t)
	timers := (&fakeTimers{}).install(s.app)
	s.requestMeetingFinish()
	s.pump("its tracks' stop", func() bool { return s.meetStop.ready })
	timers.advance(meetingResumeFor - 1)
	if !s.meetingStopped() {
		t.Fatal("ended early")
	}
	timers.advance(1)
	s.pump("its end", func() bool { return !s.meetingActive() })

	s = meetingOfWords(t, "hi")
	s.startMeeting()
	s.pump("the meeting", func() bool { return s.meetSnap.State == meeting.StateRecording && len(s.meetSnap.Live) > 0 })
	s.requestMeetingFinish()
	s.pump("the question", func() bool { return s.meetSnap.State == meeting.StateAsking })
	if q := s.meetOvView.Question; q == nil || q.Title != "Keep this meeting?" {
		t.Fatalf("one word: %+v", s.meetOvView)
	}
	s.meetingDiscard()
	s.pump("discarded", func() bool { return s.meetSnap.State == meeting.StateIdle })
}

// A pill keeps open while the pointer is on it as it is open or as it is
// closed, whatever its window last heard.
func TestMeetingPointerOnPill(t *testing.T) {
	a := recordingCard(t, meeting.ModeRecording)
	small := meetingOverlayModel{Width: 240, Height: 80, FaceW: 200, FaceH: 40}
	a.meetOvPlaced, a.meetOvFrame = small, mygo.Rectangle{X: 80, Y: 80, Width: 240, Height: 80}
	a.meetOvRest = meetingFaceRect(a.meetOvFrame, small, false)
	at := mygo.Point{}
	old := overlayCursor
	overlayCursor = func() mygo.Point { return at }
	t.Cleanup(func() { overlayCursor = old })
	edge := mygo.Point{X: a.meetOvRest.X, Y: a.meetOvRest.Y}
	for _, c := range []struct {
		at   mygo.Point
		want bool
	}{{edge, true}, {mygo.Point{X: edge.X - 1, Y: edge.Y}, false}, {mygo.Point{X: edge.X, Y: edge.Y + 40}, false}} {
		if at = c.at; a.meetingPointerOn() != c.want {
			t.Errorf("closed, pointer at %v in %v: want %v", at, a.meetOvRest, c.want)
		}
	}
	a.meetOvPlaced.FaceW = 180 // it opens narrower: its closed edge still holds it
	if at = edge; a.meetingPointerOn() {
		t.Error("closed and narrower: on")
	}
	if a.meetOvUI.over = true; !a.meetingPointerOn() {
		t.Error("open: the pointer at the closed edge closes it")
	}
}
