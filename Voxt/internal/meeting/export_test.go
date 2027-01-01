package meeting_test

import (
	"strings"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/meeting"
)

func TestExportTxtAndMarkdown(t *testing.T) {
	segs := []meeting.ExportSegment{
		{Start: 65 * time.Second, Speaker: "me", Text: "Hello", Translation: "Hi"},
		{Start: 130 * time.Second, Speaker: "s1", Text: "Reply", Translation: "Antwort"},
	}
	names := map[string]string{"s1": "Bob"}
	txt := meeting.ExportTxt(segs, names)
	if !strings.Contains(txt, "01:05 Me Hello") || !strings.Contains(txt, "-> Hi") {
		t.Fatalf("txt %q", txt)
	}
	if !strings.Contains(txt, "Bob Reply") || !strings.Contains(txt, "-> Antwort") {
		t.Fatalf("txt speaker %q", txt)
	}
	md := meeting.ExportMarkdown("Stand-up", segs, names)
	if !strings.Contains(md, "# Stand-up") || !strings.Contains(md, "> Hi") {
		t.Fatalf("md %q", md)
	}
}

// TestExportNamesNobodyAlone: with only the microphone heard no line says
// who spoke, in the files and in what the summary reads.
func TestExportNamesNobodyAlone(t *testing.T) {
	mine := []meeting.Segment{{Source: meeting.SourceMic, Speaker: "me", Start: 65 * time.Second, Text: "Hello"}}
	if txt := meeting.ExportTxt(meeting.SegmentsForExport(mine), nil); txt != "01:05 Hello" {
		t.Fatalf("txt %q", txt)
	}
	if md := meeting.ExportMarkdown("", meeting.SegmentsForExport(mine), nil); md != "**01:05** Hello" {
		t.Fatalf("md %q", md)
	}
	if record := meeting.TranscriptRecord(mine, nil); record != "Hello" {
		t.Fatalf("record %q", record)
	}
	both := append(mine, meeting.Segment{Source: meeting.SourceSystem, Speaker: "s1", Text: "Hi"})
	if record := meeting.TranscriptRecord(both, nil); record != "Me：Hello\nSpeaker 1：Hi" {
		t.Fatalf("record %q", record)
	}
}

// TestSummaryMarkdown: the title as a heading, the body, the takeaways as a
// list and the to-dos as a checklist; blank items and an empty list leave no
// heading.
func TestSummaryMarkdown(t *testing.T) {
	got := meeting.SummaryMarkdown(meeting.Summary{
		Title: " Weekly sync ", Body: "We talked about the release.",
		Takeaways: []string{"We ship on Friday", " ", "The login page may slip"}, Todos: []string{"Send the notes", " ", "Book the room"},
	}, "Key takeaways", "To-dos")
	want := "# Weekly sync\n\nWe talked about the release.\n\n## Key takeaways\n\n- We ship on Friday\n- The login page may slip\n\n## To-dos\n\n- [ ] Send the notes\n- [ ] Book the room"
	if got != want {
		t.Errorf("got %q, want %q", got, want)
	}
	if got := meeting.SummaryMarkdown(meeting.Summary{Body: "No decisions.", Takeaways: []string{" "}, Todos: []string{""}}, "Key takeaways", "To-dos"); got != "No decisions." {
		t.Errorf("without takeaways and to-dos: %q", got)
	}
}
