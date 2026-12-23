package main

import (
	"context"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/meeting"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// The context written for the next meeting, even just before Start, goes
// into the meeting that starts, and the setting is cleared for the one after.
func TestNextMeetingContextMovesIntoTheMeeting(t *testing.T) {
	s := meetingOfWords(t, "let us begin the weekly meeting now")
	s.mvUI.next.text = "Roadmap review with Priya \n"
	s.autosaveNextMeetingContext(true, true) // typed; the typing timer has not saved it yet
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
	s.mvUI.next.text = "Budget, Q3"
	s.saveNextMeetingContext()
	s.meetingDiscard()
	s.pump("discarded again", func() bool { return s.meetSnap.State == meeting.StateIdle })
	s.drain(300 * time.Millisecond) // the discard's own post
	if got := s.prefs.Features.Meeting.NextContext; got != "Budget, Q3" {
		t.Fatalf("the discard replaced the next meeting's context: %q", got)
	}
}

// The Meetings page has the next meeting's context, saved when the field
// loses the focus; a meeting's page shows its own in a folded row, the
// field when unfolded, and saves an edit to the meeting when the page closes.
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
	a.navigate("/meetings")
	frames(tt)
	title, ok := tt.Find("Context for the next meeting")
	if !ok {
		t.Fatalf("no context for the next meeting (%q)", firstTexts(tt))
	}
	tt.ClickAt(title.X+20, title.Y+title.H+20) // the field under its title
	frames(tt)
	tt.Type("Budget, Q3")
	frames(tt)
	if err := tt.Click("Weekly sync"); err != nil { // the field loses the focus
		t.Fatalf("%v (%q)", err, firstTexts(tt))
	}
	frames(tt)
	if got := a.lib.settings.Get().Features.Meeting.NextContext; got != "Budget, Q3" {
		t.Fatalf("the next meeting's context saved as %q", got)
	}
	if _, ok := tt.Find("Roadmap review with Priya"); !ok {
		t.Fatalf("the folded row does not show the meeting's context (%q)", firstTexts(tt))
	}
	if err := tt.ClickControl("Context for this meeting"); err != nil {
		t.Fatalf("%v (%q)", err, tt.AccessLabels())
	}
	frames(tt)
	if _, ok := tt.Find("Reprocess or correct the transcript to apply a change."); !ok || a.mvUI.detail.context.text != "Roadmap review with Priya" {
		t.Fatalf("the meeting's context is not shown unfolded: field %q (%q)", a.mvUI.detail.context.text, firstTexts(tt))
	}
	a.mvUI.detail.context.text = "Roadmap review with Priya and Chen"
	a.autosaveMeetingContext("m-ctx", true, true)
	a.closeMeetingDetail() // before the typing timer
	waitFor(t, func() { frames(tt) }, func() bool {
		mt, _, err := repo.Meeting(ctx, "m-ctx")
		return err == nil && mt.Context == "Roadmap review with Priya and Chen"
	})
}
