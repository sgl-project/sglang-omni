package main

import (
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/local"
	"github.com/sgl-project/sglang-omni/Voxt/internal/meeting"
)

// Once a meeting ends its card follows the final pass, then says where the
// meeting is, with Open; it goes by itself. A pass that failed stays visible
// with its Continue processing entry point.
func TestMeetingCardAfterTheEnd(t *testing.T) {
	a, _, _ := newTestApp(t)
	timers := detectClock(t, a)
	giveAIService(t, a)
	a.meetingChanged(meeting.Snapshot{ID: "m1", State: meeting.StateRecording})
	a.meetingChanged(meeting.Snapshot{ID: "m1", State: meeting.StateFinishing, Stage: meeting.StageTranscribing, Progress: 0.4})
	if v := a.meetOvView; !v.Visible || v.Note != "Transcribing the recording · 40%" || v.Controls || v.Dot != meetingDotOff {
		t.Fatalf("while it is written: %+v", v)
	}
	a.meetingChanged(meeting.Snapshot{State: meeting.StateIdle})
	if v := a.meetOvView; !v.Visible || !v.Saved || v.Note != "" {
		t.Fatalf("filed: %+v", v)
	}
	if a.notice != nil {
		t.Fatalf("a notice beside the card: %+v", a.notice)
	}
	timers.advance(meetingSavedFor - 1)
	if !a.meetOvView.Visible {
		t.Fatal("the card went early")
	}
	timers.advance(1)
	if a.meetOvView.Visible {
		t.Fatal("the card stayed")
	}

	b, _, _ := newTestApp(t)
	b.meetingChanged(meeting.Snapshot{ID: "m1", State: meeting.StateFinishing, Stage: meeting.StageTranscribing})
	if v := b.meetOvView; v.Saved { // no LLM service: the final transcript still runs
		t.Fatalf("without a summary, saved too early: %+v", v)
	}
	b.meetingChanged(meeting.Snapshot{ID: "m1", State: meeting.StateDone})
	if v := b.meetOvView; !v.Saved {
		t.Fatalf("without a summary, not saved after the pass: %+v", v)
	}
	b.openSavedMeeting()
	if b.router.Path() != "/meetings/m1" || b.mv.detail == nil || b.mv.detail.id != "m1" || b.meetOvView.Visible {
		t.Fatalf("Open: at %q, card %+v", b.router.Path(), b.meetOvView)
	}

	c, _, _ := newTestApp(t)
	c.meetingChanged(meeting.Snapshot{ID: "m1", State: meeting.StateFinishing})
	c.meetingChanged(meeting.Snapshot{ID: "m1", State: meeting.StateInterrupted})
	if v := c.meetOvView; !v.Visible || v.Problem == nil || v.Problem.ActionKind != meetingProblemActionReprocess {
		t.Fatalf("interrupted: %+v", v)
	}
	// The next meeting takes the card over.
	b.meetingChanged(meeting.Snapshot{ID: "m2", State: meeting.StateRecording})
	if v := b.meetOvView; !v.Visible || v.Saved || v.ID != "m2" {
		t.Fatalf("the next meeting: %+v", v)
	}
}

// giveAIService gives the app an LLM service, for the summary.
func giveAIService(t *testing.T, a *app) {
	t.Helper()
	a.local = withChat(&fakeLocal{}, &fakeChat{})
	if len(a.installed(local.LLM)) == 0 {
		t.Fatal("no language model")
	}
}
