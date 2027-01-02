package meeting_test

import (
	"context"
	"fmt"
	"github.com/sgl-project/sglang-omni/Voxt/internal/compose"
	"strings"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/llm"
	"github.com/sgl-project/sglang-omni/Voxt/internal/meeting"
)

type followUpChat struct {
	reqs []llm.Request
	text string
}

func (r *followUpChat) Chat(_ context.Context, req llm.Request) (llm.Response, error) {
	r.reqs = append(r.reqs, req)
	if r.text == "" {
		r.text = "answer"
	}
	return llm.Response{Text: r.text}, nil
}

func TestRelevantFollowUpContextWithinLimit(t *testing.T) {
	var lines []string
	for i := 0; i < 80; i++ {
		lines = append(lines, strings.Repeat("filler ", 120)+strings.Repeat("x", 40))
	}
	transcript := strings.Join(lines, "\n")
	ctx := meeting.RelevantFollowUpContext(transcript, "specific keyword xyzzy")
	if ctx == "" {
		t.Fatal("expected context")
	}
	if n := compose.Words(ctx); n > meeting.FollowUpWindowWords {
		t.Fatalf("context %d words > %d", n, meeting.FollowUpWindowWords)
	}
}

// TestFollowUpReadsAChineseMeeting: a follow-up reads 3000 characters of a
// Chinese meeting whole, as Voxt 1.x's 6000-character budget did (a word
// budget counts each Chinese character as a word).
func TestFollowUpReadsAChineseMeeting(t *testing.T) {
	var lines []string
	for i := range 100 {
		lines = append(lines, fmt.Sprintf("对方：第%03d行我们讨论了发布计划和训练数据。", i))
	}
	transcript := strings.Join(lines, "\n")
	if ctx := meeting.RelevantFollowUpContext(transcript, "预算"); !strings.Contains(ctx, "第000行") || !strings.Contains(ctx, "第099行") {
		t.Errorf("the follow-up reads %d of %d words", compose.Words(ctx), compose.Words(transcript))
	}
}

func TestRelevantFollowUpContextSelectsRelevantWindow(t *testing.T) {
	transcript := strings.Repeat("opening discussion. ", 350) + "\n" +
		strings.Repeat("budget approval and finance decision. ", 50) + "\n" +
		strings.Repeat("closing remarks. ", 350)
	ctx := meeting.RelevantFollowUpContext(transcript, "budget approval")
	if !strings.Contains(ctx, "budget approval") {
		t.Fatalf("missing relevant window: %q", ctx)
	}
	if n := compose.Words(ctx); n > meeting.FollowUpWindowWords {
		t.Fatalf("context too long: %d words", n)
	}
}

func TestFollowUpSystemIncludesSummary(t *testing.T) {
	sum := &meeting.Summary{Title: "Budget", Body: "We approved Q2 spend."}
	sys := meeting.RenderFollowUpSystem("English", sum, "Me: hello")
	if !strings.Contains(sys, "Budget") || !strings.Contains(sys, "Q2 spend") {
		t.Fatalf("summary missing from system: %q", sys)
	}
}

func TestBuildFollowUpRequestHistoryOrder(t *testing.T) {
	history := []meeting.ChatMessage{
		{Role: "user", Content: "first"},
		{Role: "assistant", Content: "one"},
		{Role: "user", Content: "second"},
	}
	req := meeting.BuildFollowUpRequest("English", nil, "transcript bit", history, "third")
	if len(req.Messages) != 5 {
		t.Fatalf("messages %d", len(req.Messages))
	}
	if req.Messages[0].Role != llm.System {
		t.Fatalf("first role %q", req.Messages[0].Role)
	}
	for i, want := range []struct {
		role llm.Role
		text string
	}{
		{llm.User, "first"},
		{llm.Assistant, "one"},
		{llm.User, "second"},
		{llm.User, "third"},
	} {
		got := req.Messages[i+1]
		if got.Role != want.role || got.Content != want.text {
			t.Fatalf("[%d] got %q/%q want %q/%q", i, got.Role, got.Content, want.role, want.text)
		}
	}
}

func TestAnswerFollowUpCallsChat(t *testing.T) {
	chat := &followUpChat{text: "Budget was approved."}
	history := []meeting.ChatMessage{{Role: "user", Content: "prior"}, {Role: "assistant", Content: "prior answer"}}
	got, err := meeting.AnswerFollowUp(context.Background(), chat, "English", "Me: budget approval noted.", nil, history, "Who approved?", nil)
	if err != nil || got != "Budget was approved." {
		t.Fatalf("%q %v", got, err)
	}
	if len(chat.reqs) != 1 || len(chat.reqs[0].Messages) < 4 {
		t.Fatalf("req %v", chat.reqs)
	}
}

func TestEncodeParseChatRoundTrip(t *testing.T) {
	msgs := []meeting.ChatMessage{{Role: "user", Content: "q"}, {Role: "assistant", Content: "a"}}
	raw, err := meeting.EncodeChatMessages(msgs)
	if err != nil {
		t.Fatal(err)
	}
	out, err := meeting.ParseChatMessages(raw)
	if err != nil || len(out) != 2 || out[1].Content != "a" {
		t.Fatalf("%v %v", out, err)
	}
}

// TestFollowUpReadsTheEndOfALongMeeting: a question about the whole of a
// meeting too long to send reads its start and its end, with most of the
// budget used.
func TestFollowUpReadsTheEndOfALongMeeting(t *testing.T) {
	for _, lines := range []int{300, 400, 600, 700, 1000, 2000} {
		var b strings.Builder
		for i := range lines {
			fmt.Fprintf(&b, "对方：第%04d行我们讨论了发布计划和训练数据。\n", i)
		}
		b.WriteString("我：结论是周五发布。")
		for _, question := range []string{"整个会议的结论是什么？", "Give me an overall summary", "?"} {
			ctx := meeting.RelevantFollowUpContext(b.String(), question)
			if !strings.Contains(ctx, "第0000行") || !strings.Contains(ctx, "结论是周五发布") {
				t.Errorf("%d lines, %q: start read %t, end read %t", lines, question, strings.Contains(ctx, "第0000行"), strings.Contains(ctx, "结论是周五发布"))
			}
			if n := compose.Words(ctx); n > meeting.FollowUpWindowWords || n < meeting.FollowUpWindowWords*9/10 {
				t.Errorf("%d lines, %q: %d of %d words", lines, question, n, meeting.FollowUpWindowWords)
			}
		}
	}
}

// TestFollowUpFindsTheRareWordOfAQuestion: the words every part of a
// meeting has, such as "the", do not outweigh the one the question is
// about.
func TestFollowUpFindsTheRareWordOfAQuestion(t *testing.T) {
	for _, c := range []struct{ name, busy, quiet, answer, question string }{
		{"english", "Me: So the plan is what the team did with the list.\n", "Me: Then we went over our plan, as the others did.\n",
			"Other: Alice wants the budget cut by ten percent.\n", "What did Alice say about the budget?"},
		{"chinese", "对方：我们说了什么，大家说了什么，都关于计划。\n", "对方：然后大家看了一遍发布的安排，也说了什么。\n",
			"我：小林要把预算减少一成。\n", "小林关于预算说了什么？"},
	} {
		t.Run(c.name, func(t *testing.T) {
			transcript := strings.Repeat(c.busy, 1500) + strings.Repeat(c.quiet, 700) + c.answer + strings.Repeat(c.quiet, 700)
			ctx := meeting.RelevantFollowUpContext(transcript, c.question)
			if !strings.Contains(ctx, strings.TrimSpace(c.answer)) {
				t.Errorf("the answer was not read; starts %q", compose.Head(ctx, 10))
			}
			if n := compose.Words(ctx); n > meeting.FollowUpWindowWords {
				t.Errorf("%d of %d words", n, meeting.FollowUpWindowWords)
			}
		})
	}
}

// TestFollowUpReadsBothEndsWhenNoWordMatches: a question with none of the
// transcript's words, such as one in another language, does not pick the
// start of the meeting alone.
func TestFollowUpReadsBothEndsWhenNoWordMatches(t *testing.T) {
	transcript := "Me: We start with the budget.\n" + strings.Repeat("Me: Then we went through the plan for the release once more.\n", 1500) + "Me: We ship on Friday."
	ctx := meeting.RelevantFollowUpContext(transcript, "最后决定哪天发布？")
	if !strings.Contains(ctx, "We start with the budget.") || !strings.Contains(ctx, "We ship on Friday.") {
		t.Errorf("starts %q, ends %q", compose.Head(ctx, 10), ctx[max(0, len(ctx)-40):])
	}
}

// One speaker's turn is one line, however long.
func TestFollowUpReadsBothEndsOfOneLongLine(t *testing.T) {
	line := "Me: We start with the budget. " + strings.Repeat("Then we went through the plan for the release once more. ", 1500) + "We ship on Friday."
	ctx := meeting.RelevantFollowUpContext(line, "Give me an overall summary")
	if !strings.HasPrefix(ctx, "Me: We start with the budget. Then") || !strings.HasSuffix(ctx, "once more. We ship on Friday.") {
		t.Errorf("starts %q, ends %q", compose.Head(ctx, 10), ctx[max(0, len(ctx)-40):])
	}
	if n := compose.Words(ctx); n > meeting.FollowUpWindowWords || n < meeting.FollowUpWindowWords*9/10 {
		t.Errorf("%d of %d words", n, meeting.FollowUpWindowWords)
	}
}
