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

func TestLiveCorrectionReplacesItsOwnPreviewOnly(t *testing.T) {
	for _, tc := range []struct{ live, want string }{{"Box one", ""}, {"Box one and more", "and more"}} {
		m := correctionDisplayFixture(t)
		m.snap.Live = map[Source]string{SourceMic: tc.live}
		m.feedCorrection("m", []Segment{m.snap.Segments[0]})
		m.cfg.correctOverlap.take()
		if got := m.Current().Live[SourceMic]; got != tc.want {
			t.Errorf("live %q after correction = %q, want %q", tc.live, got, tc.want)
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
