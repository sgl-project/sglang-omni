package main

import (
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// TestPillQuotesTheSelection: a recording
// over a selection quotes it in the pill, on one line, after the mode's
// name, and the pill grows for it (but at its widest row, pillRowMax,
// where the quote shrinks instead); a selection whose text was not read
// is "Selected text". The quote goes when the recording ends.
func TestPillQuotesTheSelection(t *testing.T) {
	for _, c := range []struct {
		name string
		snap session.Snapshot
		want string
	}{
		{"none", session.Snapshot{}, ""},
		{"read", session.Snapshot{Selected: true, Over: "Good\nmorning,   team."}, "Good morning, team."},
		{"not read", session.Snapshot{Selected: true}, "Selected text"},
		{"switched to Translate", session.Snapshot{Kind: store.KindTranslate, Selection: "Hello"}, "Hello"},
	} {
		t.Run(c.name, func(t *testing.T) {
			a, _, _ := newTestApp(t)
			s := c.snap
			s.ID, s.State = "q1", session.Recording
			if s.Kind == "" {
				s.Kind = store.KindTranscribe
			}
			snap(a, s)
			a.refreshSessionOverlay(time.Now())
			pill := a.ov.projection.view.Pill
			if pill.Quote != c.want {
				t.Fatalf("quote %q, want %q", pill.Quote, c.want)
			}
			plain := pill
			plain.Quote = ""
			measure := func(k ovSized) (float32, bool) { w, _ := guessText(k); return w, true }
			with, _ := recordingPillRow(&pill, 0, measure)
			without, _ := recordingPillRow(&plain, 0, measure)
			if grows := with > without; c.want == "" && grows || c.want != "" && !grows && without < pillRowMax {
				t.Errorf("row %d with the quote, %d without", with, without)
			}
			s.State = session.Recognizing
			snap(a, s)
			a.refreshSessionOverlay(time.Now())
			if q := a.ov.projection.view.Pill.Quote; q != "" {
				t.Errorf("after the recording: quote %q", q)
			}
		})
	}
}

// TestPillQuoteComesMidRecording: the start's selection is read while the
// pill already records; its quote shows as it comes, not at the next
// change of the pill's text (the pill's cache missed it).
func TestPillQuoteComesMidRecording(t *testing.T) {
	a, _, _ := newTestApp(t)
	s := session.Snapshot{ID: "q2", Kind: store.KindTranscribe, State: session.Recording}
	snap(a, s)
	a.refreshSessionOverlay(time.Now())
	if q := a.ov.projection.view.Pill.Quote; q != "" {
		t.Fatalf("before the read: quote %q", q)
	}
	s.Selected, s.Over = true, "Good morning"
	snap(a, s)
	a.refreshSessionOverlay(time.Now())
	if q := a.ov.projection.view.Pill.Quote; q != "Good morning" {
		t.Errorf("after the read: quote %q", q)
	}
}
