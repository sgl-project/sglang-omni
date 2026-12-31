package meeting

import (
	"context"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/llm"
)

func correctionDisplayFixture(t *testing.T) *Manager {
	t.Helper()
	m, _, _ := correctFixture(t)
	m.id = "m"
	m.snap.ID = "m"
	m.snap.Segments = []Segment{
		{ID: "a", Source: SourceMic, Speaker: "me", Text: "Box one"},
		{ID: "b", Source: SourceMic, Speaker: "me", Text: "Box two"},
	}
	m.cfg.correctOverlap = m.startCorrectOverlap("m")
	return m
}

// The commit and the next live update need not be consecutive snapshots: the
// commit itself takes away only the preview of the track it commits.
func TestCommitSegmentClearsOnlyItsOwnPreview(t *testing.T) {
	m, _, _ := correctFixture(t)
	m.snap.Live = map[Source]string{SourceMic: "old preview", SourceSystem: "other preview"}
	previous := m.Current()

	m.commitSegment(Segment{ID: "a", Source: SourceMic, Speaker: "me", Text: "The plan is ready."}, nil)
	m.segWrites.Wait()

	got := m.Current()
	if _, ok := got.Live[SourceMic]; ok {
		t.Errorf("the committed track still shows its old preview: %q", got.Live[SourceMic])
	}
	if got.Live[SourceSystem] != "other preview" {
		t.Errorf("another track's preview changed: %q", got.Live[SourceSystem])
	}
	if previous.Live[SourceMic] != "old preview" {
		t.Errorf("an earlier snapshot lost its preview: %q", previous.Live[SourceMic])
	}
}

// A piece correction that already runs while recording replaces the same
// committed sentence on the meeting card, without waiting for the final pass.
func TestLiveCorrectionReplacesTheCommittedSentence(t *testing.T) {
	m := correctionDisplayFixture(t)
	m.feedCorrection("m", []Segment{m.snap.Segments[0]})
	m.cfg.correctOverlap.take()

	got := m.Current().Segments
	if got[0].Text != "Voxt one" || got[0].ID != "a" || got[0].Speaker != "me" {
		t.Fatalf("the corrected sentence did not replace its row in place: %+v", got[0])
	}
	if got[1].Text != "Box two" {
		t.Fatalf("another sentence changed before its correction arrived: %+v", got[1])
	}
}

// Publishing a correction changes only its committed row. Live is already an
// uncommitted tail, so neither the corrected sentence nor a new one is a prefix
// to strip from it.
func TestLiveCorrectionKeepsTheNextSentencesPrefix(t *testing.T) {
	for _, live := range []string{"Box one", "Box two"} {
		m := correctionDisplayFixture(t)
		m.snap.Live = map[Source]string{SourceMic: live}
		m.feedCorrection("m", []Segment{m.snap.Segments[0]})
		m.cfg.correctOverlap.take()

		if got := m.Current().Segments[0].Text; got != "Voxt one" {
			t.Fatalf("the committed sentence was not corrected: %q", got)
		}
		if got := m.Current().Live[SourceMic]; got != live {
			t.Errorf("live %q after correction = %q, want the whole preview", live, got)
		}
	}
}

func TestLiveCorrectionFailureKeepsTheASRFinalText(t *testing.T) {
	m := correctionDisplayFixture(t)
	m.cfg.LLM = func(context.Context, string) (SummaryChat, error) { return failingChat{}, nil }
	m.feedCorrection("m", []Segment{m.snap.Segments[0]})
	m.cfg.correctOverlap.take()
	if got := m.Current().Segments[0].Text; got != "Box one" {
		t.Fatalf("a failed correction changed the ASR text to %q", got)
	}
}

func TestLiveCorrectionDoesNotChainOntoPolishedText(t *testing.T) {
	m := correctionDisplayFixture(t)
	m.feedCorrection("m", []Segment{m.snap.Segments[0]})
	m.cfg.correctOverlap.take()
	if got := m.Current().Segments[0].Text; got != "Voxt one" {
		t.Fatalf("first correction = %q", got)
	}

	m.cfg.LLM = func(context.Context, string) (SummaryChat, error) {
		return captionChat(func(context.Context, llm.Request) (llm.Response, error) {
			return llm.Response{Text: `[{"i":0,"text":"Oops"}]`}, nil
		}), nil
	}
	m.feedCorrection("m", []Segment{m.snap.Segments[0]})
	m.cfg.correctOverlap.take()
	if got := m.Current().Segments[0].Text; got != "Voxt one" {
		t.Fatalf("a later correction chained onto the polished sentence: %q", got)
	}
}
