package meeting

import (
	"context"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// Summarizing is on from the snapshot the final pass ends with until the
// summary ends, and off before Updated runs when the summary fails (#4899 review: the card said
// "Writing the summary…" after a failed summary).
func TestSummarizingFromDoneUntilUpdated(t *testing.T) {
	m, repo, _ := correctFixture(t, store.MeetingSegment{Idx: -1, Source: store.SegmentMic, Speaker: "me", Text: "Box ships today"})
	m.cfg.Settings = func() settings.Meeting { return settings.Meeting{NoFinalPass: true} }
	m.cfg.LLM = func(context.Context, string) (SummaryChat, error) { return failingChat{}, nil }
	updated := make(chan bool, 1)
	m.cfg.Updated = func(id string) { _, ok := m.Summarizing(id); updated <- ok }
	mt, _, err := repo.Meeting(context.Background(), "m")
	if err != nil {
		t.Fatal(err)
	}
	m.mu.Lock()
	m.id = mt.ID
	m.mu.Unlock()
	atDone := make(chan bool, 1)
	m.Subscribe(func(Snapshot) {
		select {
		case atDone <- summarizing(m, mt.ID):
		default:
		}
	})
	<-atDone // Subscribe's own call
	m.runFinalize(context.Background(), mt)
	if !<-atDone {
		t.Fatal("not summarizing when the final pass ended")
	}
	select {
	case still := <-updated:
		if still {
			t.Fatal("still summarizing when Updated ran")
		}
	case <-time.After(10 * time.Second):
		t.Fatal("Updated never ran")
	}
	if summarizing(m, mt.ID) {
		t.Fatal("still summarizing after the summary failed")
	}
}

func summarizing(m *Manager, id string) bool { _, ok := m.Summarizing(id); return ok }
