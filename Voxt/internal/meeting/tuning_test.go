package meeting

import (
	"context"
	"errors"
	"slices"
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

// TestCorrectionUntuned: Voxt's own values on the same three lines: one
// request, the default thinking, no earlier turns (TestCorrectionTuning sets
// each), and no correction during the last pass with a model on this Mac
// (TestOverlapOnLocalLLM).
func TestCorrectionUntuned(t *testing.T) {
	m, _, chat := correctFixture(t,
		store.MeetingSegment{Idx: 0, Source: store.SegmentMic, Text: "Box one"},
		store.MeetingSegment{Idx: 1, Source: store.SegmentMic, Text: "Box two"},
		store.MeetingSegment{Idx: 2, Source: store.SegmentMic, Text: "Box three"},
	)
	if err := m.CorrectTranscript(context.Background(), "m"); err != nil {
		t.Fatal(err)
	}
	if len(chat.reqs) != 1 || chat.reqs[0].Thinking != correctionThinking || len(chat.reqs[0].Messages) != 2 {
		t.Fatalf("requests %+v, want one with the default thinking and no turns", chat.reqs)
	}
	m.cfg.LLMIsLocal = func(string) bool { return true }
	if o := m.startCorrectOverlap("m"); o != nil {
		t.Fatal("the switch off armed the overlap with a local model")
	}
}

// emptyOnceChat answers its first request with nothing, then as
// fixingChat does.
type emptyOnceChat struct {
	fixingChat
	asked bool
}

func (e *emptyOnceChat) Chat(ctx context.Context, req llm.Request) (llm.Response, error) {
	if !e.asked {
		e.asked = true
		e.mu.Lock()
		e.reqs = append(e.reqs, req)
		e.mu.Unlock()
		return llm.Response{}, nil
	}
	return e.fixingChat.Chat(ctx, req)
}

// TestCorrectionTurnsBounded: with turns on, an empty answer is no turn
// (the Messages API refuses an empty assistant message), and a request
// carries only the last correctTurnsKept batches.
func TestCorrectionTurnsBounded(t *testing.T) {
	var segs []store.MeetingSegment
	for i := range 5 {
		segs = append(segs, store.MeetingSegment{Idx: i, Source: store.SegmentMic, Text: "Box line"})
	}
	m, _, _ := correctFixture(t, segs...)
	chat := &emptyOnceChat{}
	m.cfg.LLM = func(context.Context, string) (SummaryChat, error) { return chat, nil }
	m.cfg.Tuning = func() settings.MeetingTuning { return settings.MeetingTuning{CorrectBatchLines: 1, CorrectTurns: true} }
	if err := m.CorrectTranscript(context.Background(), "m"); err != nil {
		t.Fatal(err)
	}
	var got []int
	for _, req := range chat.reqs {
		got = append(got, len(req.Messages))
		for _, msg := range req.Messages {
			if msg.Role == llm.Assistant && msg.Content == "" {
				t.Errorf("an empty answer went along as a turn")
			}
		}
	}
	// The first answer is empty: the second request has no turn. Then one,
	// then two batches, and never more than two.
	if want := []int{2, 2, 4, 6, 6}; !slices.Equal(got, want) {
		t.Fatalf("messages per request %v, want %v", got, want)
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

// wordyChat answers every summary request with 3000 characters, and fails
// past 100 requests.
type wordyChat struct{ n int }

func (w *wordyChat) Chat(context.Context, llm.Request) (llm.Response, error) {
	if w.n++; w.n > 100 {
		return llm.Response{}, errors.New("the summary never ended")
	}
	return llm.Response{Text: strings.Repeat("Box ships. ", 300)}, nil
}

// TestSummarySmallWindowEnds: summaries longer than half the smallest
// window the user can set still come down to one; each round sends two or
// more of them together.
func TestSummarySmallWindowEnds(t *testing.T) {
	transcript := strings.TrimSpace(strings.Repeat("Box ships today and the team agrees on it.\n", 500)) // 21500 characters
	chat := &wordyChat{}
	if _, err := generateSummary(context.Background(), chat, "", "en", transcript, 2000, 1); err != nil {
		t.Fatalf("after %d requests: %v", chat.n, err)
	}
}
