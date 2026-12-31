package meeting_test

import (
	"context"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/llm"
	"github.com/sgl-project/sglang-omni/Voxt/internal/meeting"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store/sqlitestore"
)

func TestAnswerMeetingFollowUpPersists(t *testing.T) {
	ctx := context.Background()
	dir := t.TempDir()
	s, err := sqlitestore.Open(ctx, filepath.Join(dir, "db"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { s.Close() })
	meet := store.Meeting{ID: "mf1", CreatedAt: time.Now(), Status: store.MeetingDone, Mode: store.MeetingModeMeeting}
	created, _ := s.Meetings().CreateMeeting(ctx, meet)
	if err := s.Meetings().AppendSegments(ctx, created.Seq, []store.MeetingSegment{
		{Source: store.SegmentMic, StartMS: 2000, Text: "We approved the budget."},
		{Idx: 1, Source: store.SegmentSystem, StartMS: 1000, Text: "Finance reviewed it."},
	}); err != nil {
		t.Fatal(err)
	}
	chat := &followUpChat{text: "Finance led the approval."}
	m := meeting.NewManager(meeting.Config{
		Store: s.Meetings(),
		LLM: func(context.Context, string) (meeting.SummaryChat, error) {
			return chat, nil
		},
		Settings: func() settings.Meeting { return settings.Meeting{} },
	})
	if err := m.AnswerMeetingFollowUp(ctx, "mf1", "Who approved?", nil); err != nil {
		t.Fatal(err)
	}
	mt, _, _ := s.Meetings().Meeting(ctx, "mf1")
	msgs, err := meeting.ParseChatMessages(mt.Chat)
	if err != nil || len(msgs) != 2 || msgs[0].Content != "Who approved?" || msgs[1].Content != "Finance led the approval." {
		t.Fatalf("%v %v", msgs, err)
	}
	// Re-open persists the same blob.
	if err := m.AnswerMeetingFollowUp(ctx, "mf1", "Any risks?", nil); err != nil {
		t.Fatal(err)
	}
	mt, _, _ = s.Meetings().Meeting(ctx, "mf1")
	msgs, _ = meeting.ParseChatMessages(mt.Chat)
	if len(msgs) != 4 || msgs[2].Content != "Any risks?" {
		t.Fatalf("round 2: %+v", msgs)
	}
	if len(chat.reqs) != 2 || len(chat.reqs[1].Messages) != 4 {
		t.Fatalf("second request should include prior history: %d msgs", len(chat.reqs[1].Messages))
	}
	prompt := chat.reqs[1].Messages[0].Content
	if i := strings.Index(prompt, "Finance reviewed it."); i < 0 || i >= strings.Index(prompt, "We approved the budget.") {
		t.Fatalf("recovered turn out of order: %s", prompt)
	}
}

// interruptedChat answers after during has run, once.
type interruptedChat struct {
	text   string
	during func()
}

func (c *interruptedChat) Chat(context.Context, llm.Request) (llm.Response, error) {
	if during := c.during; during != nil {
		c.during = nil
		during()
	}
	return llm.Response{Text: c.text}, nil
}

// TestSummaryAndFollowUpTogether: a question asked while the summary is
// written, and a summary written while a question is answered, are both
// kept: the later save used to undo the earlier one.
func TestSummaryAndFollowUpTogether(t *testing.T) {
	const summary = `{"transcript_summary":{"title":"New title","content":"new body"},"todo_list":[]}`
	for _, summaryFirst := range []bool{true, false} {
		ctx := context.Background()
		s, err := sqlitestore.Open(ctx, filepath.Join(t.TempDir(), "db"))
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { s.Close() })
		created, err := s.Meetings().CreateMeeting(ctx, store.Meeting{ID: "m", CreatedAt: time.Now(), Status: store.MeetingDone, Mode: store.MeetingModeMeeting, Title: "Old title"})
		if err != nil {
			t.Fatal(err)
		}
		if err := s.Meetings().AppendSegments(ctx, created.Seq, []store.MeetingSegment{{Source: store.SegmentMic, Text: "We approved the budget."}}); err != nil {
			t.Fatal(err)
		}
		var chat *interruptedChat
		m := meeting.NewManager(meeting.Config{
			Store:    s.Meetings(),
			LLM:      func(context.Context, string) (meeting.SummaryChat, error) { return chat, nil },
			Settings: func() settings.Meeting { return settings.Meeting{} },
		})
		summarize := func() error { return m.GenerateMeetingSummary(ctx, "m") }
		ask := func() error { return m.AnswerMeetingFollowUp(ctx, "m", "Who approved?", nil) }
		outer, inner, outerText, innerText := summarize, ask, summary, "Finance."
		if !summaryFirst {
			outer, inner, outerText, innerText = ask, summarize, "Finance.", summary
		}
		first := &interruptedChat{text: outerText}
		first.during = func() {
			chat = &interruptedChat{text: innerText}
			if err := inner(); err != nil {
				t.Error(err)
			}
		}
		chat = first
		if err := outer(); err != nil {
			t.Fatal(err)
		}
		got, _, err := s.Meetings().Meeting(ctx, "m")
		if err != nil {
			t.Fatal(err)
		}
		messages, err := meeting.ParseChatMessages(got.Chat)
		if err != nil || len(messages) != 2 || messages[1].Content != "Finance." {
			t.Errorf("summary first %v: the chat is %+v, %v", summaryFirst, messages, err)
		}
		if stored, ok := meeting.ParseStoredSummary(got.Summary); !ok || got.Title != "New title" || stored.Body != "new body" {
			t.Errorf("summary first %v: title %q, summary %q", summaryFirst, got.Title, got.Summary)
		}
	}
}
