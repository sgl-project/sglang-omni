package meeting

import (
	"context"
	"errors"
	"fmt"
	"strings"
	"sync"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/compose"
	"github.com/sgl-project/sglang-omni/Voxt/internal/llm"
	"github.com/sgl-project/sglang-omni/Voxt/internal/llm/llmtest"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// TestCorrectionTuning: the dictation's part size sets the lines of a
// correction request and the meeting row its thinking; each request logs
// its timing without text, and the thinking that went out (the user's
// settings lowered "high" to "none" here).
func TestCorrectionTuning(t *testing.T) {
	m, _, chat := correctFixture(t,
		store.MeetingSegment{Idx: 0, Source: store.SegmentMic, Text: "Box one"},
		store.MeetingSegment{Idx: 1, Source: store.SegmentMic, Text: "Box two"},
		store.MeetingSegment{Idx: 2, Source: store.SegmentMic, Text: "Box three"},
	)
	m.cfg.Tuning = func() settings.MeetingTuning {
		return settings.MeetingTuning{CorrectThinking: "high"}
	}
	m.cfg.Clean = func() settings.CleanTuning { return settings.CleanTuning{PartWords: 2} } // a request a line
	chat.effort = "none"
	var logs []string
	var logMu sync.Mutex // the batches go out together, each logs as it lands
	m.cfg.Log = func(msg string) {
		logMu.Lock()
		defer logMu.Unlock()
		logs = append(logs, msg)
	}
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
		// Nothing was corrected while it recorded: the batches start the
		// conversation, each going on from those before it.
		if want := 2 + 2*i; len(req.Messages) != want {
			t.Errorf("request %d has %d messages, want %d", i, len(req.Messages), want)
		}
	}
	if len(logs) != 3 || !strings.Contains(logs[0], "correction batch of 1 lines") || !strings.Contains(logs[0], "1 lines answered") || !strings.Contains(logs[0], " cached)") || !strings.Contains(logs[0], "thinking none") || strings.Contains(strings.Join(logs, ""), "Box") {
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

// TestCorrectionTurnsLikeDictation: the meeting's correction sends its
// batches as a dictation sends its parts, with the same switch
// (settings.CleanTuning.SeparateParts): by default each batch goes on from
// the ones before as turns of one conversation, from the pieces corrected
// while it records to the lines left after it ends; switched on, each
// batch goes alone. The system prompt is the same in every request, so the
// service's prompt cache keeps it. A piece whose answer was empty is asked
// again after the meeting; the lines corrected while it recorded are not.
func TestCorrectionTurnsLikeDictation(t *testing.T) {
	for _, separate := range []bool{false, true} {
		t.Run(fmt.Sprintf("separate %t", separate), func(t *testing.T) {
			var segs []store.MeetingSegment
			for i, text := range []string{"Box a", "Box b", "Box c", "Box d", "Box e"} {
				segs = append(segs, store.MeetingSegment{Idx: i, Source: store.SegmentMic, Text: text})
			}
			m, repo, _ := correctFixture(t, segs...)
			chat := &emptyOnceChat{}
			m.cfg.LLM = func(context.Context, string) (SummaryChat, error) { return chat, nil }
			m.cfg.Tuning = func() settings.MeetingTuning { return settings.MeetingTuning{} }
			m.cfg.Clean = func() settings.CleanTuning { return settings.CleanTuning{SeparateParts: separate} }
			o := m.startCorrectOverlap("m")
			m.cfg.correctOverlap = o
			for _, text := range []string{"Box a", "Box b", "Box c"} {
				m.feedCorrection("m", []Segment{{Text: text}})
			}
			if err := m.CorrectTranscript(context.Background(), "m"); err != nil {
				t.Fatal(err)
			}
			if len(chat.reqs) != 4 {
				t.Fatalf("%d requests, want a, b, c, then a, d and e", len(chat.reqs))
			}
			if separate {
				for i, req := range chat.reqs {
					if len(req.Messages) != 2 || req.Messages[0].Content != chat.reqs[0].Messages[0].Content {
						t.Errorf("request %d: %d messages, or a system prompt of its own", i, len(req.Messages))
					}
				}
			} else {
				llmtest.Conversation(t, chat.reqs)
				if n := len(chat.reqs[3].Messages); n != 8 {
					t.Errorf("the correction after the meeting carries %d messages, want the system prompt, 3 turns and its own", n)
				}
			}
			_, stored, _ := repo.Meeting(context.Background(), "m")
			for _, s := range stored {
				if !strings.HasPrefix(s.Text, "Voxt ") {
					t.Errorf("line %d not corrected: %q", s.Idx, s.Text)
				}
			}
		})
	}
}

// TestSummaryWindowTuned: the window setting is the chunk size for a
// meeting the model refuses whole; with Voxt's own (3,000 words) this
// short meeting is one chunk, the whole again, and stays refused.
func TestSummaryWindowTuned(t *testing.T) {
	for _, c := range []struct {
		window int
		ok     bool
	}{{0, false}, {15, true}} {
		m, _, chat := summaryFixture(t, 9)
		m.cfg.Tuning = func() settings.MeetingTuning { return settings.MeetingTuning{SummaryWindowWords: c.window} }
		chat.fail = func(q string) bool { return strings.Contains(q, "line0 ") && strings.Contains(q, "line8 ") }
		if err := m.GenerateMeetingSummary(context.Background(), "m"); (err == nil) != c.ok {
			t.Errorf("window %d: err %v after %d requests", c.window, err, len(chat.prompts))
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
	transcript := strings.TrimSpace(strings.Repeat("Box ships today and the team agrees on it.\n", 500)) // 4500 words
	chat := &wordyChat{}
	if _, err := generateSummary(context.Background(), chat, "", "en", transcript, 500, 1, 0, nil); err != nil {
		t.Fatalf("after %d requests: %v", chat.n, err)
	}
}

// TestCorrectionLargeGlossaryInUserMessage: a dictionary too large to send
// whole sends each batch's terms in its user message, as dictation does,
// so the system prompt is the same for every batch.
func TestCorrectionLargeGlossaryInUserMessage(t *testing.T) {
	m, _, _ := correctFixture(t,
		store.MeetingSegment{Idx: 0, Source: store.SegmentMic, Text: "Term1 is here"},
		store.MeetingSegment{Idx: 1, Source: store.SegmentMic, Text: "Term2 is here"},
	)
	var terms []compose.Term
	for i := range compose.GlossaryAllUpTo + 5 {
		terms = append(terms, compose.Term{Term: fmt.Sprintf("Term%d", i)})
	}
	m.cfg.Context = func(context.Context) TranscriptContext { return TranscriptContext{Terms: terms} }
	chat := &recordChat{}
	m.cfg.LLM = func(context.Context, string) (SummaryChat, error) { return chat, nil }
	m.cfg.Tuning = func() settings.MeetingTuning { return settings.MeetingTuning{} }
	m.cfg.Clean = func() settings.CleanTuning { return settings.CleanTuning{PartWords: 3, PartsTogether: 1} } // a request a line
	if err := m.CorrectTranscript(context.Background(), "m"); err != nil {
		t.Fatal(err)
	}
	if len(chat.reqs) != 2 {
		t.Fatalf("%d requests, want 2", len(chat.reqs))
	}
	a, b := chat.reqs[0].Messages, chat.reqs[1].Messages
	if a[0].Content != b[0].Content || strings.Contains(a[0].Content, "Term1") {
		t.Errorf("the system prompt carries the batch's terms:\n%s\n---\n%s", a[0].Content, b[0].Content)
	}
	if user := a[len(a)-1].Content; !strings.Contains(user, "- Term1") || strings.Contains(user, "- Term2") {
		t.Errorf("first batch's user message: %s", user)
	}
}

// recordChat keeps the requests and corrects nothing.
type recordChat struct {
	mu   sync.Mutex
	reqs []llm.Request
}

func (r *recordChat) Chat(_ context.Context, req llm.Request) (llm.Response, error) {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.reqs = append(r.reqs, req)
	return llm.Response{Text: "[]"}, nil
}
