package meeting

import (
	"context"
	"errors"
	"fmt"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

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
		// Nothing was corrected while it recorded: no conversation to join.
		if len(req.Messages) != 2 {
			t.Errorf("request %d has %d messages, want 2", i, len(req.Messages))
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

// TestCorrectionTurnsLikeDictation: the pieces corrected while the
// meeting records are turns of one conversation, as a dictation's pieces
// are cleaned up: each carries the ones before it, an empty answer is no
// turn (the Messages API refuses an empty assistant message), and the
// system prompt says that the transcript comes as several messages, from
// the first turn, so it is the same for every request and the service's
// prompt cache keeps the turns before. After
// it, every line not yet corrected joins that conversation; the lines
// corrected while it recorded are not asked again. Cleaning up each piece
// on its own sends no turns.
func TestCorrectionTurnsLikeDictation(t *testing.T) {
	for _, separate := range []bool{false, true} {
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
			o.take()
		}
		if err := m.CorrectTranscript(context.Background(), "m"); err != nil {
			t.Fatal(err)
		}
		llmtest.Conversation(t, chat.reqs) // as TestEarlyCleanCatchesUpAt45Seconds checks a dictation's
		var got []int
		for _, req := range chat.reqs {
			got = append(got, len(req.Messages))
			if strings.Contains(req.Messages[0].Content, compose.LinesTurnsNote(compose.English)) == separate {
				t.Errorf("separate %t: the system prompt says otherwise about turns", separate)
			}
		}
		// Three pieces: a's answer is empty, so b has no turn and c has b's.
		// After it a, d and e in one request, after b's and c's turns.
		want := []int{2, 2, 4, 6}
		if separate {
			want = []int{2, 2, 2, 2}
		}
		if !slices.Equal(got, want) {
			t.Errorf("separate %t: messages per request %v, want %v", separate, got, want)
		}
		_, stored, _ := repo.Meeting(context.Background(), "m")
		for _, s := range stored {
			if !strings.HasPrefix(s.Text, "Voxt ") {
				t.Errorf("separate %t: line %d not corrected: %q", separate, s.Idx, s.Text)
			}
		}
	}
}

// TestSummaryWindowTuned: a transcript longer than the summary window the
// user set is summarised in several requests; by default in one.
func TestSummaryWindowTuned(t *testing.T) {
	line := strings.Repeat("Box ships today. ", 10)
	for _, c := range []struct {
		window, atLeast int
	}{{0, 1}, {40, 2}} {
		m, _, chat := correctFixture(t,
			store.MeetingSegment{Idx: -1, Source: store.SegmentMic, Speaker: "me", Text: line},
			store.MeetingSegment{Idx: -1, Source: store.SegmentMic, Speaker: "me", Text: line},
			store.MeetingSegment{Idx: -1, Source: store.SegmentMic, Speaker: "me", Text: line},
		)
		m.cfg.Tuning = func() settings.MeetingTuning { return settings.MeetingTuning{SummaryWindowWords: c.window} }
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
	transcript := strings.TrimSpace(strings.Repeat("Box ships today and the team agrees on it.\n", 500)) // 4500 words
	chat := &wordyChat{}
	if _, err := generateSummary(context.Background(), chat, "", "en", transcript, 500, 1); err != nil {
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

// TestCorrectionLogCountsTurnsSent: the log says how many earlier turns a
// batch carries, not how many the meeting has had (llm.MaxTurns at most).
func TestCorrectionLogCountsTurnsSent(t *testing.T) {
	var turns []llm.Message
	for i := range 30 {
		turns = append(turns, llm.Message{Role: llm.User, Content: fmt.Sprint("ask ", i)}, llm.Message{Role: llm.Assistant, Content: "[]"})
	}
	var logged string
	c := &corrector{chat: &fixingChat{}, turns: func() []llm.Message { return turns }, log: func(msg string) { logged = msg }, now: time.Now}
	if _, err := c.batch(context.Background(), []store.MeetingSegment{{Idx: 0, Text: "Box one"}}); err != nil {
		t.Fatal(err)
	}
	if want := fmt.Sprintf("(%d earlier turns,", len(llm.Recent(turns, llm.MaxTurns))/2); !strings.Contains(logged, want) {
		t.Errorf("log %q, want %q", logged, want)
	}
}
