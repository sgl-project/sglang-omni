package session

import (
	"strings"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// TestTask: a task's text is neither inserted, saved as a note, shown in
// the card nor the last result; its history entry stays. With the card on
// too.
func TestTask(t *testing.T) {
	notes := &memNotes{}
	h := newHarness(t, &fakeFile{text: " tidy the folder "}, nil, func(c *Config, s *settings.Settings) {
		c.Notes = notes
		s.Features.Transcribe.ShowCard = true
	})
	id, err := h.m.Start(StartRequest{Kind: store.KindTranscribe, Target: slack, Task: true})
	if err != nil {
		t.Fatal(err)
	}
	h.speak(id, 5)
	end := h.rec.wait(t)
	if end.State != Done || end.Result != "tidy the folder" || !end.Task || end.Note || end.Inserted || end.Card || end.Delivery != "" {
		t.Errorf("end %+v", end)
	}
	if got, _ := notes.List(t.Context()); len(got) != 0 || len(h.text.pastes()) != 0 || h.m.Last() != "" {
		t.Errorf("notes %+v, %d pastes, last %q", got, len(h.text.pastes()), h.m.Last())
	}
	if es := h.hist.all(); len(es) != 1 || es[0].ID != id {
		t.Errorf("history %+v", es)
	}
}

// TestTaskReadsASlowSelection: a task reads the selection while the user
// speaks, so a long one gets Rewrite's time, not Translate's: it came back
// empty, and the task went without its context.
func TestTaskReadsASlowSelection(t *testing.T) {
	long := strings.Repeat("A paragraph of a chat's answer.\n\n", 200)
	sel := &fakeSelector{text: long, delay: 200 * time.Millisecond}
	h := newHarness(t, &fakeFile{text: " sum this up "}, nil, func(c *Config, s *settings.Settings) {
		c.Select = sel
		c.ReadTimeout, c.RewriteReadTimeout = 50*time.Millisecond, 5*time.Second
	})
	id, err := h.m.Start(StartRequest{Kind: store.KindTranscribe, Target: slack, Task: true})
	if err != nil {
		t.Fatal(err)
	}
	h.speak(id, 5)
	if end := h.rec.wait(t); end.State != Done || end.Selection != long {
		t.Errorf("end %s, %d characters of %d", end.State, len(end.Selection), len(long))
	}
	if p := sel.params(); len(p) != 1 || p[0].TerminalCopy != "" || p[0].CopyTimeoutMS != rewriteCopyMS {
		t.Errorf("selection params %+v", p)
	}
}

func TestTaskSelectionWithoutCopy(t *testing.T) {
	for _, selection := range []string{"", "selected text"} {
		sel := &fakeSelector{text: selection, copyText: "unrelated chat text"}
		h := newHarness(t, &fakeFile{text: "make a list"}, nil, func(c *Config, s *settings.Settings) { c.Select = sel })
		id, err := h.m.Start(StartRequest{Kind: store.KindTranscribe, Target: slack, Task: true, SelectionWithoutCopy: true})
		if err != nil {
			t.Fatal(err)
		}
		h.speak(id, 5)
		end := h.rec.wait(t)
		if end.State != Done || end.Selection != selection {
			t.Fatalf("selection %q, state %s", end.Selection, end.State)
		}
		if p := sel.params(); len(p) != 1 || p[0].AllowCopy {
			t.Fatalf("task must use accessibility only: %+v", p)
		}
	}
}
