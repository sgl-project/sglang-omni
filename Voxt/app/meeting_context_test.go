package main

import (
	"context"
	"testing"
	"time"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/meeting"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// The context written for the next meeting goes into the meeting that starts, and the setting is cleared for the one after.
func TestNextMeetingContextMovesIntoTheMeeting(t *testing.T) {
	s := meetingOfWords(t, "let us begin the weekly meeting now")
	s.setNextMeetingContext("Roadmap review with Priya \n")
	s.startMeeting()
	s.pump("the meeting", func() bool { return s.meetSnap.State == meeting.StateRecording })
	mt, _, err := s.lib.store.Meetings().Meeting(context.Background(), s.meetSnap.ID)
	if err != nil || mt.Context != "Roadmap review with Priya" {
		t.Fatalf("the meeting's context %q, error %v", mt.Context, err)
	}
	s.pump("the setting cleared", func() bool { return s.prefs.Features.Meeting.NextContext == "" })
	if got := s.lib.settings.Get().Features.Meeting.NextContext; got != "" {
		t.Fatalf("the next meeting's context is still saved: %q", got)
	}
	s.meetingDiscard()
	s.pump("discarded", func() bool { return s.meetSnap.State == meeting.StateIdle })
	// A meeting started by mistake gives its context back to the next one.
	s.pump("the context back", func() bool { return s.prefs.Features.Meeting.NextContext == "Roadmap review with Priya" })

	// What was written for the next meeting meanwhile stays.
	s.startMeeting()
	s.pump("the second meeting", func() bool {
		return s.meetSnap.State == meeting.StateRecording && s.prefs.Features.Meeting.NextContext == ""
	})
	s.setNextMeetingContext("Budget, Q3")
	s.meetingDiscard()
	s.pump("discarded again", func() bool { return s.meetSnap.State == meeting.StateIdle })
	s.drain(300 * time.Millisecond) // the discard's own post
	if got := s.prefs.Features.Meeting.NextContext; got != "Budget, Q3" {
		t.Fatalf("the discard replaced the next meeting's context: %q", got)
	}
}

// The Meetings page has a row for the next meeting's context, a meeting's
// page one for its own; each opens the sheet that edits it.
func TestMeetingContextFields(t *testing.T) {
	a, _, tt := newTestApp(t)
	repo := a.lib.store.Meetings()
	ctx := context.Background()
	if _, err := repo.CreateMeeting(ctx, store.Meeting{
		ID: "m-ctx", CreatedAt: time.Date(2026, 11, 8, 10, 0, 0, 0, time.UTC),
		Status: store.MeetingDone, Mode: store.MeetingModeMeeting, Title: "Weekly sync", Context: "Roadmap review with Priya",
	}); err != nil {
		t.Fatal(err)
	}
	tt.SetSize(windowWidth, 900)
	edit := func(row, sub, text string) {
		t.Helper()
		frames(tt)
		clickControl(t, tt, row)
		frames(tt)
		if !hasExact(tt, sub) {
			t.Fatalf("no sheet %q (%q)", sub, firstTexts(tt))
		}
		tt.Key(ui.Cmd, ui.KeyA)
		tt.Type(text)
		frames(tt)
		clickControl(t, tt, "Save")
		frames(tt)
	}
	a.navigate("/meetings")
	edit("Context for the next meeting", "Topic, names and terms. The next meeting takes it, then this is cleared", "Budget, Q3")
	if got := a.lib.settings.Get().Features.Meeting.NextContext; got != "Budget, Q3" || !hasExact(tt, "Budget, Q3") {
		t.Fatalf("the next meeting's context saved as %q", got)
	}
	a.openMeetingDetail("m-ctx")
	waitFor(t, func() { frames(tt) }, func() bool { return hasExact(tt, "Roadmap review with Priya") })
	edit("Context for this meeting", "Topic, names and terms. Reprocess or correct the transcript to use a change", "Roadmap review with Priya and Chen")
	waitFor(t, func() { frames(tt) }, func() bool {
		mt, _, err := repo.Meeting(ctx, "m-ctx")
		return err == nil && mt.Context == "Roadmap review with Priya and Chen"
	})
}
