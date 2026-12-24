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

// TestSummaryMarkdown: the title as a heading, the body, and the to-dos as
// a checklist; blank to-dos and an empty list leave no heading.
func TestSummaryMarkdown(t *testing.T) {
	got := meeting.SummaryMarkdown(meeting.Summary{Title: " Weekly sync ", Body: "We ship on Friday.", Todos: []string{"Send the notes", " ", "Book the room"}}, "To-dos")
	want := "# Weekly sync\n\nWe ship on Friday.\n\n## To-dos\n\n- [ ] Send the notes\n- [ ] Book the room"
	if got != want {
		t.Errorf("got %q, want %q", got, want)
	}
	if got := meeting.SummaryMarkdown(meeting.Summary{Body: "No decisions.", Todos: []string{""}}, "To-dos"); got != "No decisions." {
		t.Errorf("without to-dos: %q", got)
	}
}
