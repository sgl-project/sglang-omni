package main

import (
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/meeting"
)

func TestMeetingCardShowsEachWrapUpStage(t *testing.T) {
	a, _, _ := newTestApp(t)
	giveAIService(t, a)
	a.meetingChanged(meeting.Snapshot{ID: "m1", State: meeting.StateRecording})
	a.meetingChanged(meeting.Snapshot{ID: "m1", State: meeting.StateFinishing, Stage: meeting.StageSaving})
	if got := a.meetOvView.Note; got != "Saving the meeting" {
		t.Errorf("saving note = %q", got)
	}
	a.meetingChanged(meeting.Snapshot{ID: "m1", State: meeting.StateFinishing, Stage: meeting.StageTranscribing, Progress: 0.4})
	if got := a.meetOvView.Note; got != "Transcribing the recording · 40%" {
		t.Errorf("transcribing note = %q", got)
	}
	a.meetingChanged(meeting.Snapshot{ID: "m1", State: meeting.StateFinishing, Stage: meeting.StageSummary})
	if got := a.meetOvView.Note; got != "Writing the summary" {
		t.Errorf("summary note = %q", got)
	}
}

func TestMeetingCardWithoutLLMDoesNotSaveBeforeTheFinalPass(t *testing.T) {
	a, _, _ := newTestApp(t)
	timers := detectClock(t, a)
	a.meetingChanged(meeting.Snapshot{ID: "m1", State: meeting.StateRecording})
	a.meetingChanged(meeting.Snapshot{ID: "m1", State: meeting.StateFinishing, Stage: meeting.StageTranscribing, Progress: 0.25})
	if a.meetOvAfter.saved {
		t.Fatal("the card was marked saved while the final transcript was still running")
	}
	timers.advance(2 * meetingSavedFor)
	if !a.meetOvView.Visible {
		t.Fatal("the card closed before the final transcript finished")
	}
	a.meetingChanged(meeting.Snapshot{ID: "m1", State: meeting.StateDone})
	if !a.meetOvAfter.saved || !a.meetOvView.Saved {
		t.Fatalf("the finished meeting was not saved: %+v", a.meetOvView)
	}
}

func TestMeetingCardKeepsInterruptedMeetingVisible(t *testing.T) {
	a, _, _ := newTestApp(t)
	a.meetingChanged(meeting.Snapshot{ID: "m1", State: meeting.StateRecording})
	a.meetingChanged(meeting.Snapshot{ID: "m1", State: meeting.StateFinishing, Stage: meeting.StageTranscribing})
	a.meetingChanged(meeting.Snapshot{ID: "m1", State: meeting.StateInterrupted})
	v := a.meetOvView
	if !v.Visible || v.Saved || v.Problem == nil {
		t.Fatalf("interrupted card = %+v", v)
	}
	if v.Problem.Action != "Continue processing" || v.Problem.ActionKind != "reprocess" || v.Problem.ActionID != "m1" {
		t.Errorf("continue action = %+v", v.Problem)
	}
	if v.Dot != meetingDotProblem {
		t.Errorf("interrupted dot = %q", v.Dot)
	}
}
