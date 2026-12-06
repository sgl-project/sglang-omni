package meeting

import (
	"context"
	"strings"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/llm"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// TestCorrectionTuning: the meeting rows set the lines of a correction
// request, its thinking, and whether it carries the requests before it;
// each request logs its timing without text.
func TestCorrectionTuning(t *testing.T) {
	m, _, chat := correctFixture(t,
		store.MeetingSegment{Idx: 0, Source: store.SegmentMic, Text: "Box one"},
		store.MeetingSegment{Idx: 1, Source: store.SegmentMic, Text: "Box two"},
		store.MeetingSegment{Idx: 2, Source: store.SegmentMic, Text: "Box three"},
	)
	m.cfg.Tuning = func() settings.MeetingTuning {
		return settings.MeetingTuning{CorrectBatchLines: 1, CorrectThinking: "high", CorrectTurns: true}
	}
	var logs []string
	m.cfg.Log = func(msg string) { logs = append(logs, msg) }
	if err := m.CorrectTranscript(context.Background(), "m"); err != nil {
		t.Fatal(err)
	}
	if len(chat.reqs) != 3 {
		t.Fatalf("%d requests, want one a line", len(chat.reqs))
	}
	for i, req := range chat.reqs {
		if req.Thinking == nil || req.Thinking.Effort != "high" {
			t.Errorf("request %d thinking %+v", i, req.Thinking)
		}
		// The system prompt, two turns for each request before, the ask.
		if want := 2 + 2*i; len(req.Messages) != want {
			t.Errorf("request %d has %d messages, want %d", i, len(req.Messages), want)
		}
	}
	if len(chat.reqs[2].Messages) == 6 && chat.reqs[2].Messages[2].Role != llm.Assistant {
		t.Errorf("the earlier turn is not the answer: %+v", chat.reqs[2].Messages[2])
	}
	if len(logs) != 3 || !strings.Contains(logs[0], "correction batch of 1 lines") || strings.Contains(strings.Join(logs, ""), "Box") {
		t.Errorf("logs %q", logs)
	}
}

// TestCorrectionBatchRunesTuned: a request ends at the characters the
// user set.
func TestCorrectionBatchRunesTuned(t *testing.T) {
	m, _, chat := correctFixture(t,
		store.MeetingSegment{Idx: 0, Source: store.SegmentMic, Text: "Box one"},
		store.MeetingSegment{Idx: 1, Source: store.SegmentMic, Text: "Box two"},
	)
	m.cfg.Tuning = func() settings.MeetingTuning { return settings.MeetingTuning{CorrectBatchRunes: 10} }
	if err := m.CorrectTranscript(context.Background(), "m"); err != nil {
		t.Fatal(err)
	}
	if len(chat.reqs) != 2 {
		t.Fatalf("%d requests, want 2", len(chat.reqs))
	}
}

// TestSummaryWindowTuned: a transcript longer than the summary window the
// user set is summarised in several requests; by default in one.
func TestSummaryWindowTuned(t *testing.T) {
	line := strings.Repeat("Box ships today. ", 10)
	for _, c := range []struct {
		window, atLeast int
	}{{0, 1}, {200, 2}} {
		m, _, chat := correctFixture(t,
			store.MeetingSegment{Idx: -1, Source: store.SegmentMic, Speaker: "me", Text: line},
			store.MeetingSegment{Idx: -1, Source: store.SegmentMic, Speaker: "me", Text: line},
			store.MeetingSegment{Idx: -1, Source: store.SegmentMic, Speaker: "me", Text: line},
		)
		m.cfg.Tuning = func() settings.MeetingTuning { return settings.MeetingTuning{SummaryWindowRunes: c.window} }
		m.correctAndSummarize(context.Background(), "m")
		summaries := 0
		for _, req := range chat.reqs {
			if req.Messages[0].Role != llm.System {
				summaries++
			}
		}
		if c.window == 0 && summaries != 1 || summaries < c.atLeast {
			t.Errorf("window %d: %d summary requests", c.window, summaries)
		}
	}
}

// TestOverlapOnLocalLLM: with the switch on, a model on this Mac corrects
// during the final pass too.
func TestOverlapOnLocalLLM(t *testing.T) {
	m, _, _ := correctFixture(t, store.MeetingSegment{Idx: -1, Source: store.SegmentMic, Text: "Box"})
	m.cfg.LLMIsLocal = func(string) bool { return true }
	m.cfg.Tuning = func() settings.MeetingTuning { return settings.MeetingTuning{OverlapOnLocalLLM: true} }
	if o := m.startCorrectOverlap("m"); o == nil {
		t.Fatal("the switch on did not arm the overlap with a local model")
	}
}
