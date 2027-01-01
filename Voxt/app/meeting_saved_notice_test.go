package main

import (
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/local"
	"github.com/sgl-project/sglang-omni/Voxt/internal/meeting"
)

// Once a meeting ends its card says how far its final pass is, then that the
// summary is being written, then where the meeting is, with Open; it goes by
// itself. A pass that failed keeps it, with Continue processing.
func TestMeetingCardAfterTheEnd(t *testing.T) {
	a, _, _ := newTestApp(t)
	timers := detectClock(t, a)
	giveAIService(t, a)
	a.meetingChanged(meeting.Snapshot{ID: "m1", State: meeting.StateRecording})
	a.meetingChanged(meeting.Snapshot{ID: "m1", State: meeting.StateFinishing, Stage: meeting.StageTranscribing, Progress: 0.4})
	if v := a.meetOvView; !v.Visible || v.Saved || v.Note != "Finishing the meeting… 40%" || v.Controls || v.Dot != meetingDotOff {
		t.Fatalf("while it is transcribed again: %+v", v)
	}
	a.meetingChanged(meeting.Snapshot{ID: "m1", State: meeting.StateFinishing, Stage: meeting.StageTranscribing, Progress: 0.95})
	if v := a.meetOvView; v.Note != "Finishing the meeting… 95%" {
		t.Fatalf("the card keeps up with the pass: %q", v.Note)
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
	b.meetingChanged(meeting.Snapshot{ID: "m1", State: meeting.StateFinishing})
	if v := b.meetOvView; v.Saved || v.Note != "Finishing the meeting…" { // no LLM service, but the recording is still transcribed again
		t.Fatalf("without a summary, while it finishes: %+v", v)
	}
	b.meetingChanged(meeting.Snapshot{State: meeting.StateIdle})
	if v := b.meetOvView; !v.Visible || !v.Saved {
		t.Fatalf("without a summary, filed: %+v", v)
	}
	b.openSavedMeeting()
	if b.router.Path() != "/meetings/m1" || b.mv.detail == nil || b.mv.detail.id != "m1" || b.meetOvView.Visible {
		t.Fatalf("Open: at %q, card %+v", b.router.Path(), b.meetOvView)
	}

	c, _, _ := newTestApp(t)
	c.meetingChanged(meeting.Snapshot{ID: "m1", State: meeting.StateFinishing})
	c.meetingChanged(meeting.Snapshot{ID: "m1", State: meeting.StateInterrupted})
	if v := c.meetOvView; !v.Visible || !v.Unfinished || v.Saved || v.Note != "" {
		t.Fatalf("interrupted: the card says it did not finish: %+v", v)
	}
	c.continueUnfinishedMeeting()
	if c.meetOvView.Visible || c.savedNotice != "" {
		t.Fatalf("Continue processing: card %+v, notice %q", c.meetOvView, c.savedNotice)
	}
	// Its pass runs again: the card follows it from the start.
	c.meetingChanged(meeting.Snapshot{ID: "m1", State: meeting.StateFinishing, Stage: meeting.StageTranscribing, Progress: 0.2})
	if v := c.meetOvView; !v.Visible || v.Unfinished || v.Note != "Finishing the meeting… 20%" {
		t.Fatalf("processing again: %+v", v)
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

// What the ended meeting's card draws: the progress alone while the final pass
// runs, and after a pass that failed the sentence with both buttons, until the
// user presses one of them.
func TestMeetingCardDrawsTheEnd(t *testing.T) {
	a, _, _ := newTestApp(t)
	timers := detectClock(t, a)
	a.meetingChanged(meeting.Snapshot{ID: "m1", State: meeting.StateRecording})
	a.meetingChanged(meeting.Snapshot{ID: "m1", State: meeting.StateFinishing, Stage: meeting.StageTranscribing, Progress: 0.4})
	tt, _ := meetingCardTester(t, a, false)
	if !hasExact(tt, "Finishing the meeting… 40%") || has(tt, "Saved to Meetings") || has(tt, "Open") {
		t.Fatalf("while it finishes: %q", tt.Texts())
	}

	a.meetingChanged(meeting.Snapshot{ID: "m1", State: meeting.StateInterrupted})
	timers.advance(time.Hour)
	tt, _ = meetingCardTester(t, a, false)
	for _, text := range []string{"This meeting didn’t finish", "Open", "Continue processing"} {
		if !hasExact(tt, text) {
			t.Errorf("after a pass that failed there is no %q: %q", text, tt.Texts())
		}
	}
	if has(tt, "Saved to Meetings") || has(tt, "Finishing the meeting") {
		t.Errorf("after a pass that failed: %q", tt.Texts())
	}
	if err := tt.ClickControl("Continue processing"); err != nil {
		t.Fatal(err)
	}
	if a.meetOvView.Visible {
		t.Errorf("Continue processing left the card: %+v", a.meetOvView)
	}
}
