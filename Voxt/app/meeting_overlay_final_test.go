package main

import (
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/meeting"
)

// A committed sentence is the ASR final text. Its row replaces the streaming
// preview in place; a new open sentence remains a separate, unfinished row.
func TestMeetingOverlayCommittedSentenceReplacesPreview(t *testing.T) {
	final := meetingCardLine("final", "me", "Hello there.")
	s := meeting.Snapshot{Live: map[meeting.Source]string{meeting.SourceMic: "Hello there."}}
	rows := meetingOverlayRows(s)
	if len(rows) != 1 || !rows[0].Live {
		t.Fatalf("the streaming preview did not show before the commit: %+v", rows)
	}

	// commitSegment appends the final row and clears this source's live tail.
	s.Segments = []meeting.Segment{final}
	s.Live = map[meeting.Source]string{}
	rows = meetingOverlayRows(s)
	if len(rows) != 1 || rows[0].Text != final.Text || rows[0].Live || rows[0].SpeakerID != "me" || rows[0].Who != "You" {
		t.Fatalf("a committed sentence did not replace its preview in place: %+v", rows)
	}

	s.Live[meeting.SourceMic] = "And now"
	rows = meetingOverlayRows(s)
	if len(rows) != 2 || rows[0].Text != final.Text || rows[0].Live {
		t.Fatalf("the committed row changed while the next sentence was open: %+v", rows)
	}
	if rows[1].Text != "And now" || !rows[1].Live || rows[1].SpeakerID != "me" || rows[1].Who != "You" {
		t.Fatalf("the open sentence is not the unchanged streaming preview: %+v", rows)
	}
}

// snapshot.Live holds only the uncommitted tail, so an open sentence is shown
// whole even when it starts like the sentence that committed before it.
func TestMeetingOverlayOpenSentenceKeepsItsFirstWords(t *testing.T) {
	for _, tc := range []struct{ name, committed, live string }{
		{"Chinese", "我们先过一下进度。", "我觉得可以"},
		{"English", "The plan is ready.", "The next step"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			rows := meetingOverlayRows(meeting.Snapshot{
				Segments: []meeting.Segment{meetingCardLine("final", "me", tc.committed)},
				Live:     map[meeting.Source]string{meeting.SourceMic: tc.live},
			})
			if len(rows) != 2 || rows[0].Text != tc.committed || rows[0].Live {
				t.Fatalf("the committed row changed: %+v", rows)
			}
			if rows[1].Text != tc.live || !rows[1].Live {
				t.Fatalf("open preview = %+v, want the whole %q", rows[1], tc.live)
			}
		})
	}
}

// Replacing the preview must not move the line that the user is reading.
func TestMeetingOverlayFinalReplacementKeepsLinePlace(t *testing.T) {
	a, _, _ := newTestApp(t)
	a.meetSnap = meeting.Snapshot{ID: "m1", State: meeting.StateRecording, Mode: meeting.ModeMeeting,
		Live: map[meeting.Source]string{meeting.SourceMic: "Hello there."}}
	tt, _ := meetingCardTester(t, a, false)
	before, ok := tt.Find("Hello there.")
	if !ok {
		t.Fatal("the streaming preview is not visible")
	}

	a.meetSnap.Segments = []meeting.Segment{meetingCardLine("final", "me", "Hello there.")}
	a.meetSnap.Live = map[meeting.Source]string{} // commitSegment clears the old preview
	tt, _ = meetingCardTester(t, a, false)
	after, ok := tt.Find("Hello there.")
	if !ok {
		t.Fatal("the committed sentence is not visible")
	}
	if after != before {
		t.Fatalf("the committed sentence moved from %+v to %+v", before, after)
	}
}
