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

// promptChat keeps every message the model was sent.
type promptChat struct{ sent []string }

func (c *promptChat) Chat(_ context.Context, req llm.Request) (llm.Response, error) {
	for _, m := range req.Messages {
		c.sent = append(c.sent, m.Content)
	}
	return llm.Response{Text: `{"transcript_summary":{"title":"T","content":"B"},"todo_list":[]}`}, nil
}

// With no main language set ("Same as the app"), the prompts name the
// meeting's language: a Chinese meeting was summarized in English (#4011),
// and an English one in Chinese while the model was left to guess (12-03).
func TestMeetingPromptsLanguage(t *testing.T) {
	zh := []string{"我们下周把预算定下来。", "好的，财务那边我来跟进。"}
	en := []string{"Let's lock the budget next week.", "Sure, I will follow up with finance on that."}
	fr := []string{"On fixe le budget la semaine prochaine.", "D'accord, je m'occupe des finances."}
	for _, tc := range []struct {
		name, main, spoken string
		said               []string
		want               string
	}{
		{"unset chinese", "", "", zh, "Chinese"},
		{"blank chinese", "  ", "", zh, "Chinese"},
		{"unset english", "", "", en, "English"},
		{"unset french", "", "", fr, "the language most of the transcript is in"},
		{"french shared words", "", "", []string{"On a fini.", "On a le budget."}, "the language most of the transcript is in"},
		{"spanish shared word", "", "", []string{"Vamos a revisar el presupuesto.", "Hasta mañana."}, "the language most of the transcript is in"},
		{"unset portuguese", "", "", []string{"A gente vai fazer a reunião do projeto", "e a entrega do relatório a partir de amanhã"}, "the language most of the transcript is in"},
		{"unset dutch", "", "", []string{"We hebben in de planning", "is het of we dat doen in de week"}, "the language most of the transcript is in"},
		{"unset italian", "", "", []string{"I colleghi sono in riunione.", "Ci vediamo a breve."}, "the language most of the transcript is in"},
		{"unset japanese", "", "", []string{"予算を確認しましょう。", "来週までにお願いします。"}, "Japanese"},
		{"unset korean", "", "", []string{"예산을 확인합시다.", "다음 주까지 부탁합니다."}, "Korean"},
		{"spoken language", "", "ja", en, "Japanese"},
		{"set", "Japanese · 日本語", "en", zh, "Japanese · 日本語"},
	} {
		summary, followUp := "User's main language:\n"+tc.want, "User main language: "+tc.want
		t.Run(tc.name, func(t *testing.T) {
			ctx := context.Background()
			s, err := sqlitestore.Open(ctx, filepath.Join(t.TempDir(), "db"))
			if err != nil {
				t.Fatal(err)
			}
			t.Cleanup(func() { s.Close() })
			created, err := s.Meetings().CreateMeeting(ctx, store.Meeting{ID: "ml", CreatedAt: time.Now(), Status: store.MeetingDone, Mode: store.MeetingModeMeeting})
			if err != nil {
				t.Fatal(err)
			}
			if err := s.Meetings().AppendSegments(ctx, created.Seq, []store.MeetingSegment{
				{Idx: 0, Source: store.SegmentMic, Text: tc.said[0]},
				{Idx: 1, Source: store.SegmentSystem, Text: tc.said[1]},
			}); err != nil {
				t.Fatal(err)
			}
			chat := &promptChat{}
			m := meeting.NewManager(meeting.Config{
				Store:        s.Meetings(),
				LLM:          func(context.Context, string) (meeting.SummaryChat, error) { return chat, nil },
				Settings:     func() settings.Meeting { return settings.Meeting{Lang: tc.spoken} },
				MainLanguage: func() string { return tc.main },
			})
			if err := m.GenerateMeetingSummary(ctx, "ml"); err != nil {
				t.Fatal(err)
			}
			if got := strings.Join(chat.sent, "\n---\n"); !strings.Contains(got, summary) {
				t.Errorf("summary prompt lacks %q:\n%s", summary, got)
			}
			chat.sent = nil
			if err := m.AnswerMeetingFollowUp(ctx, "ml", "Who follows up?", nil); err != nil {
				t.Fatal(err)
			}
			if got := strings.Join(chat.sent, "\n---\n"); !strings.Contains(got, followUp) {
				t.Errorf("follow-up prompt lacks %q:\n%s", followUp, got)
			}
		})
	}
	if got := meeting.RenderFollowUpSystem("", nil, "我：好的"); !strings.Contains(got, "User main language: the language most of the transcript is in") {
		t.Errorf("follow-up system with no language:\n%s", got)
	}
}
