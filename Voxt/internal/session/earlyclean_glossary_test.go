package session

import (
	"fmt"
	"strings"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// TestEarlyCleanLargeGlossary: with a dictionary over
// compose.GlossaryAllUpTo terms, stretches are cleaned early too, each
// request with the terms its own text mentions; the tail joins the
// stretch's conversation.
func TestEarlyCleanLargeGlossary(t *testing.T) {
	terms := make([]store.Term, 31)
	for i := range terms {
		terms[i] = store.Term{Term: fmt.Sprintf("Term%02d", i), Enabled: true}
	}
	first := strings.Repeat("一", 295) + "Term00"
	full := first + strings.Repeat("二", 293) + "Term30"
	model := &fakeLLM{text: "clean"}
	r := newEarlyUnitRun(t, model, terms)
	r.hearPiece(first)
	output := r.cleanUpFirst(full)
	if output.err != nil {
		t.Fatal(output.err)
	}
	reqs := model.requests()
	if len(reqs) != 2 {
		t.Fatalf("%d requests, want the stretch's and the tail's", len(reqs))
	}
	for i, want := range []struct {
		chars     int
		term, not string
		messages  int
	}{{301, "- Term00", "- Term30", 2}, {600, "- Term30", "- Term00", 4}} {
		req := reqs[i]
		message := req.Messages[len(req.Messages)-1].Content
		if req.InputChars != want.chars || len(req.Messages) != want.messages || !strings.Contains(message, want.term) || strings.Contains(message, want.not) {
			t.Errorf("request %d: InputChars %d, %d messages, message %q; want %d, %d and only %s", i+1, req.InputChars, len(req.Messages), message, want.chars, want.messages, want.term)
		}
	}
}
