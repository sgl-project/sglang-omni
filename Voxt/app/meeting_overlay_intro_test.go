package main

import (
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/meeting"
)

// The first meeting's card introduces the three modes; picking one changes
// nothing until Got it.
func TestMeetingIntro(t *testing.T) {
	a := recordingCard(t, meeting.ModeCaptions)
	a.followMeetingIntro(a.meetSnap)
	tt, m := meetingCardTester(t, a, false)
	if !tt.HasText("Voxt records in three ways") || tt.HasText("The fourth line.") || a.meetOvView.Shape != meetingShapeChat || m.FaceW != meetingCardW {
		t.Fatalf("the first meeting: %q in %+v", tt.Texts(), m)
	}
	if done, ok := tt.Find("Got it"); !ok || done.Y+done.H > float32(m.Height) {
		t.Fatalf("Got it at %+v (found %v) in %+v", done, ok, m)
	}
	if err := tt.Click("Voice memo"); err != nil {
		t.Fatal(err)
	}
	if tt, _ = meetingCardTester(t, a, false); a.meetOvIntro.pick != meeting.ModeRecording || a.meetSnap.Mode != meeting.ModeCaptions || !tt.HasText("Got it") {
		t.Fatalf("picked %q in %+v", a.meetOvIntro.pick, a.meetSnap)
	}
	if err := tt.Click("Meeting"); err != nil {
		t.Fatal(err)
	}
	if err := tt.Click("Got it"); err != nil {
		t.Fatal(err)
	}
	if tt, _ = meetingCardTester(t, a, false); tt.HasText("Got it") || !a.prefs.Features.Meeting.IntroSeen {
		t.Fatalf("after Got it: %q", tt.Texts())
	}
	second := a.meetSnap
	second.ID = "m2"
	if a.followMeetingIntro(second); a.meetOvIntro.id != "" {
		t.Fatal("the second meeting has it too")
	}
}

// A first meeting that ends without Got it counts; a talk being shown has
// no introduction, and leaves it for the next.
func TestMeetingIntroOnce(t *testing.T) {
	a := recordingCard(t, meeting.ModeCaptions)
	talk := a.meetSnap
	talk.Presenting = true
	if a.followMeetingIntro(talk); a.meetOvIntro.id != "" || a.prefs.Features.Meeting.IntroSeen {
		t.Fatal("a talk shows the introduction")
	}
	a.followMeetingIntro(a.meetSnap)
	ended := a.meetSnap
	ended.State = meeting.StateFinishing
	if a.followMeetingIntro(ended); !a.prefs.Features.Meeting.IntroSeen || a.meetOvIntro.id != "" {
		t.Fatal("the meeting ended, and the introduction comes again")
	}
}

// The dot and the time pause and resume, and no word says it is paused.
func TestMeetingCardTimePauses(t *testing.T) {
	a := recordingCard(t, meeting.ModeMeeting)
	tt, _ := meetingCardTester(t, a, true)
	if _, ok := tt.Find("Recording, 12:04. Pause"); !ok {
		t.Fatalf("recording: %q", tt.AccessLabels())
	}
	a.meetSnap.State = meeting.StatePaused
	tt, _ = meetingCardTester(t, a, false)
	if _, ok := tt.Find("Paused at 12:04. Resume"); !ok || hasExact(tt, "Paused") {
		t.Fatalf("paused: %q, %q", tt.AccessLabels(), tt.Texts())
	}
}

// The order of ⋯, by shape.
func TestMeetingMoreOrder(t *testing.T) {
	for _, test := range []struct {
		mode meeting.Mode
		want string
	}{
		{meeting.ModeMeeting, "mode-meeting mode-captions mode-recording | copy | context dictionary | discard"},
		{meeting.ModeCaptions, "mode-meeting mode-captions mode-recording | move only-translation | copy | context dictionary | discard"},
		{meeting.ModeRecording, "mode-meeting mode-captions mode-recording | copy | context dictionary | discard"},
	} {
		a := recordingCard(t, test.mode)
		a.meetSnap.Translate = "en"
		a.syncMeetingOverlay()
		got := ""
		for i, item := range a.meetOvView.MoreItems {
			if item.Rule {
				got += " |"
			}
			if i > 0 {
				got += " "
			}
			got += item.ID
		}
		if got != test.want {
			t.Errorf("%s: %q, want %q", test.mode, got, test.want)
		}
	}
}

// The face goes from one size to the next about its bottom right corner,
// from where it is; a pill opens at once.
func TestMeetingFaceMotion(t *testing.T) {
	now := time.Now()
	var f meetingFaceMotion
	if f.head(now, 120, 36, true, false) || f.size(now) != [2]float32{120, 36} {
		t.Fatalf("the first size: %+v", f)
	}
	if f.head(now, 250, 36, true, false) || f.size(now) != [2]float32{250, 36} {
		t.Fatalf("a pill opens: %+v", f)
	}
	if !f.head(now, 400, 200, false, false) || f.dur != motionPanel || f.size(now) != [2]float32{250, 36} {
		t.Fatalf("a pill unfolds: %+v", f)
	}
	mid := f.size(now.Add(motionPanel / 4))
	if mid[0] <= 250 || mid[0] >= 400 || f.size(now.Add(motionPanel)) != [2]float32{400, 200} {
		t.Fatalf("on the way: %v", mid)
	}
	later := now.Add(motionPanel / 4)
	if !f.head(later, 120, 36, true, false) || f.size(later) != mid {
		t.Fatalf("back from the way: %v, want %v", f.size(later), mid)
	}
	if room := f.room(meetingOverlayModel{FaceW: 120, FaceH: 36}); !room.Moving || float32(room.FaceW) < mid[0]-1 || float32(room.FaceH) < mid[1]-1 {
		t.Fatalf("no room for it: %+v", room)
	}
	if f.head(later, 400, 200, false, true) || f.size(later) != [2]float32{400, 200} {
		t.Fatalf("less motion: %+v", f)
	}
}
