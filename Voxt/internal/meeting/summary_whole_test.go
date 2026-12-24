package meeting

import (
	"cmp"
	"context"
	"fmt"
	"slices"
	"strings"
	"sync"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/llm"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// summaryChat answers each summary request with a summary and keeps the
// prompts; fail refuses a request with a 400 (why, or a context-length
// one when empty).
type summaryChat struct {
	mu      sync.Mutex
	prompts []string
	fail    func(prompt string) bool
	why     string
}

func (c *summaryChat) Chat(_ context.Context, req llm.Request) (llm.Response, error) {
	c.mu.Lock()
	defer c.mu.Unlock()
	q := req.Messages[len(req.Messages)-1].Content
	c.prompts = append(c.prompts, q)
	if c.fail != nil && c.fail(q) {
		return llm.Response{}, llm.HTTPError("p", "m", 400, cmp.Or(c.why, "maximum context length exceeded"), 0)
	}
	text := fmt.Sprintf(`{"transcript_summary":{"title":"T","content":"summary %d"},"todo_list":[]}`, len(c.prompts))
	if req.OnDelta != nil { // streamed in three pieces
		third := len(text) / 3
		req.OnDelta(text[:third])
		req.OnDelta(text[third : 2*third])
		req.OnDelta(text[2*third:])
	}
	return llm.Response{Text: text}, nil
}

// summaryFixture is a meeting of n lines, with summary windows of three
// lines should the whole meeting not fit.
func summaryFixture(t *testing.T, n int) (*Manager, store.Meetings, *summaryChat) {
	var rows []store.MeetingSegment
	for i := range n {
		rows = append(rows, store.MeetingSegment{Idx: i, Source: store.SegmentMic, Speaker: "me", StartMS: int64(i) * 1000, EndMS: int64(i)*1000 + 500, Text: fmt.Sprintf("line%d word word word", i), Final: true})
	}
	m, repo, _ := correctFixture(t, rows...)
	chat := &summaryChat{}
	m.cfg.LLM = func(context.Context, string) (SummaryChat, error) { return chat, nil }
	m.cfg.Tuning = func() settings.MeetingTuning { return settings.MeetingTuning{SummaryWindowWords: 15} }
	return m, repo, chat
}

// TestSummaryWholeMeetingInOneRequest: the summary asks once, with the
// whole meeting, however small the window setting: windows summarised on
// their own and joined, or as turns, lost the meeting's start
// (behavior.md 5.31c).
func TestSummaryWholeMeetingInOneRequest(t *testing.T) {
	m, repo, chat := summaryFixture(t, 9)
	ctx := context.Background()
	if err := m.GenerateMeetingSummary(ctx, "m"); err != nil {
		t.Fatal(err)
	}
	if len(chat.prompts) != 1 || !strings.Contains(chat.prompts[0], "line0 ") || !strings.Contains(chat.prompts[0], "line8 ") {
		t.Fatalf("%d requests, want one with the whole meeting: %q", len(chat.prompts), chat.prompts)
	}
	if mt, _, _ := repo.Meeting(ctx, "m"); !strings.Contains(mt.Summary, "summary 1") {
		t.Errorf("summary %q", mt.Summary)
	}
}

// TestSummaryFallsBackToWindows: a model that refuses the whole meeting
// as too long (in words Voxt knows as a context limit, or a plain 400)
// gets it window by window, then the summaries joined.
func TestSummaryFallsBackToWindows(t *testing.T) {
	for _, why := range []string{"", "prompt has 210000 tokens, over the 131072 allowed"} {
		m, repo, chat := summaryFixture(t, 9)
		chat.fail = func(q string) bool { return strings.Contains(q, "line0 ") && strings.Contains(q, "line8 ") }
		chat.why = why
		ctx := context.Background()
		if err := m.GenerateMeetingSummary(ctx, "m"); err != nil {
			t.Fatalf("refused with %q: %v", why, err)
		}
		if len(chat.prompts) < 3 {
			t.Errorf("refused with %q: %d requests, want the whole, then windows", why, len(chat.prompts))
		}
		if mt, _, _ := repo.Meeting(ctx, "m"); !strings.Contains(mt.Summary, "summary") {
			t.Errorf("refused with %q, no summary: %q", why, mt.Summary)
		}
	}
}

// TestSummaryHalvesAWindowTheModelRefuses: a model with a small context
// (a local server set to 4k) refuses a window of the usual size too, and
// an hour's meeting was left without its summary.
func TestSummaryHalvesAWindowTheModelRefuses(t *testing.T) {
	for _, local := range []bool{false, true} {
		m, repo, chat := summaryFixture(t, 9)
		m.cfg.LLMIsLocal = func(string) bool { return local }
		chat.fail = func(q string) bool { return strings.Count(q, " word word word") > 1 } // room for one line
		ctx := context.Background()
		if err := m.GenerateMeetingSummary(ctx, "m"); err != nil {
			t.Fatalf("local %v: %v", local, err)
		}
		if mt, _, _ := repo.Meeting(ctx, "m"); !strings.Contains(mt.Summary, "summary") {
			t.Errorf("local %v, no summary: %q", local, mt.Summary)
		}
	}
}

// TestManualCorrectionStillSummarizes: correcting a stored meeting from its
// page skipped the summary when a batch of the correction failed, and the
// meeting kept its transcript with no summary.
func TestManualCorrectionStillSummarizes(t *testing.T) {
	m, repo, chat := summaryFixture(t, 3)
	chat.fail = func(q string) bool { return strings.Contains(q, `{"i":`) }
	ctx := context.Background()
	if err := m.CorrectAndSummarize(ctx, "m"); err == nil {
		t.Error("the failed correction was not reported")
	}
	if mt, _, _ := repo.Meeting(ctx, "m"); !strings.Contains(mt.Summary, "summary") {
		t.Errorf("no summary after a failed correction: %q", mt.Summary)
	}
}

// TestSummaryLocalModelGoesByWindows: a model served on this Mac may cut a
// long prompt short without an error, so it gets the meeting window by
// window from the first request on.
func TestSummaryLocalModelGoesByWindows(t *testing.T) {
	m, _, chat := summaryFixture(t, 9)
	m.cfg.LLMIsLocal = func(string) bool { return true }
	if err := m.GenerateMeetingSummary(context.Background(), "m"); err != nil {
		t.Fatal(err)
	}
	if q := chat.prompts[0]; strings.Contains(q, "line0 ") && strings.Contains(q, "line8 ") {
		t.Errorf("a local model was sent the whole meeting at once:\n%s", q)
	}
}

// TestSummaryTakesTheLastWord: proofreading keeps a speaker's
// self-corrections, and a summary read "ten, no, twenty" as people who
// disagree; the prompt tells the model to take what was said last.
func TestSummaryTakesTheLastWord(t *testing.T) {
	m, _, chat := summaryFixture(t, 2)
	if err := m.GenerateMeetingSummary(context.Background(), "m"); err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(chat.prompts[0], "a self-correction is not a disagreement") {
		t.Errorf("the summary prompt does not say how to read a self-correction:\n%s", chat.prompts[0])
	}
}

// TestSummaryDropsRepeatedTodos: a model caught in a loop repeats a
// to-do; the summary keeps each one once, in its first place.
func TestSummaryDropsRepeatedTodos(t *testing.T) {
	s, err := ParseSummary(`{"transcript_summary":{"title":"T","content":"c"},"todo_list":["ship it"," ship it","test it","ship it"]}`)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(s.Todos, []string{"ship it", "test it"}) {
		t.Errorf("to-dos %q, want each once", s.Todos)
	}
}

// TestSummaryLengthFollowsTheMeeting: the summary may run 1200 characters
// per 20 minutes of meeting, 1200 to 3600; a 60-minute meeting held to
// 1200 kept 68 of 120 key points offline, at 3600 it kept 89. A user's own
// template without the variable is sent as written.
func TestSummaryLengthFollowsTheMeeting(t *testing.T) {
	for _, c := range []struct {
		minutes int
		own     string
		want    string
	}{
		{5, "", "within 1200 characters"},
		{30, "", "within 1800 characters"},
		{60, "", "within 3600 characters"},
		{120, "", "within 3600 characters"},
		{60, "Sum up in 500 characters: {{TRANSCRIPT_RECORD}}", "in 500 characters"},
	} {
		end := int64(c.minutes) * 60000
		m, _, _ := correctFixture(t,
			store.MeetingSegment{Idx: 0, Source: store.SegmentMic, Speaker: "me", StartMS: 0, EndMS: 900, Text: "hello", Final: true},
			store.MeetingSegment{Idx: 1, Source: store.SegmentMic, Speaker: "me", StartMS: end - 900, EndMS: end, Text: "bye", Final: true})
		chat := &summaryChat{}
		m.cfg.LLM = func(context.Context, string) (SummaryChat, error) { return chat, nil }
		if c.own != "" {
			s := m.cfg.Settings()
			s.Prompt = c.own
			m.cfg.Settings = func() settings.Meeting { return s }
		}
		if err := m.GenerateMeetingSummary(context.Background(), "m"); err != nil {
			t.Fatal(err)
		}
		if q := chat.prompts[0]; !strings.Contains(q, c.want) || strings.Contains(q, VarSummaryChars) {
			t.Errorf("%d minutes, template %q: the prompt does not say %q:\n%s", c.minutes, c.own, c.want, q)
		}
	}
}

// TestSummaryWindowsWriteShort: by windows (a local model here), each
// window's summary keeps the shortest limit and only the last round gets
// the meeting's: four windows of a 60-minute meeting each allowed 3600
// characters would take a local model minutes.
func TestSummaryWindowsWriteShort(t *testing.T) {
	var rows []store.MeetingSegment
	for i := range 9 {
		at := int64(i) * 450000 // 7.5 minutes apart, the last ending at 60
		rows = append(rows, store.MeetingSegment{Idx: i, Source: store.SegmentMic, Speaker: "me", StartMS: at, EndMS: at + 450000, Text: fmt.Sprintf("line%d word word word", i), Final: true})
	}
	m, _, _ := correctFixture(t, rows...)
	chat := &summaryChat{}
	m.cfg.LLM = func(context.Context, string) (SummaryChat, error) { return chat, nil }
	m.cfg.Tuning = func() settings.MeetingTuning { return settings.MeetingTuning{SummaryWindowWords: 15} }
	m.cfg.LLMIsLocal = func(string) bool { return true }
	if err := m.GenerateMeetingSummary(context.Background(), "m"); err != nil {
		t.Fatal(err)
	}
	last := len(chat.prompts) - 1
	if last < 2 {
		t.Fatalf("%d requests, want windows and a join", len(chat.prompts))
	}
	for i, q := range chat.prompts {
		want := "within 1200 characters"
		if i == last {
			want = "within 3600 characters"
		}
		if !strings.Contains(q, want) {
			t.Errorf("request %d of %d does not say %q", i+1, last+1, want)
		}
	}
}

// TestSummaryReadsTheMeetingInOrder: the summary reads both tracks' lines
// in the order they were said, not one track after the other as the
// store keeps them.
func TestSummaryReadsTheMeetingInOrder(t *testing.T) {
	m, _, _ := correctFixture(t,
		store.MeetingSegment{Idx: 0, Source: store.SegmentMic, Speaker: "me", StartMS: 0, EndMS: 900, Text: "first question", Final: true},
		store.MeetingSegment{Idx: 1, Source: store.SegmentMic, Speaker: "me", StartMS: 2000, EndMS: 2900, Text: "second question", Final: true},
		store.MeetingSegment{Idx: 2, Source: store.SegmentSystem, StartMS: 1000, EndMS: 1900, Text: "first answer", Final: true})
	chat := &summaryChat{}
	m.cfg.LLM = func(context.Context, string) (SummaryChat, error) { return chat, nil }
	if err := m.GenerateMeetingSummary(context.Background(), "m"); err != nil {
		t.Fatal(err)
	}
	q := chat.prompts[0]
	if a, b, c := strings.Index(q, "first question"), strings.Index(q, "first answer"), strings.Index(q, "second question"); a < 0 || !(a < b && b < c) {
		t.Errorf("the summary read the lines out of order:\n%s", q)
	}
}

// TestSummaryJoinReadsPartsAsText: a joining round gets the parts'
// summaries as numbered plain text, told they are parts of one meeting:
// given them as JSON in place of a transcript, the model answered with
// the last part, and a one-sentence window became the meeting's summary.
func TestSummaryJoinReadsPartsAsText(t *testing.T) {
	chat := &summaryChat{}
	record := strings.Repeat("Box ships today and the team agrees. ", 40)
	if _, err := generateSummary(context.Background(), chat, "", "en", record, 100, 1, 0, nil); err != nil {
		t.Fatal(err)
	}
	join := chat.prompts[len(chat.prompts)-1]
	if !strings.HasPrefix(join, summaryJoin) || !strings.Contains(join, "Part 1: T\nsummary") || !strings.Contains(join, "Part 2: T\nsummary") {
		t.Errorf("the join round did not read numbered parts:\n%s", join)
	}
	// The template names transcript_summary too: look for the parts' own JSON.
	if strings.Contains(join, `"title":"T"`) {
		t.Errorf("the join round read the parts as JSON:\n%s", join)
	}
}

// TestSummaryStreamsItsDraft: the summary request streams, and the
// meeting shows its title and text as they come; a summary asked again
// shows as being written meanwhile.
func TestSummaryStreamsItsDraft(t *testing.T) {
	m, _, _ := summaryFixture(t, 3)
	var drafts []Summary
	writing := true
	m.cfg.SummaryDraft = func(id string, d Summary) {
		if id == "m" {
			drafts = append(drafts, d)
			_, ok := m.Summarizing(id)
			writing = writing && ok
		}
	}
	if err := m.GenerateMeetingSummary(context.Background(), "m"); err != nil {
		t.Fatal(err)
	}
	if _, still := m.Summarizing("m"); !writing || still {
		t.Errorf("summarizing while written %v, after %v; want true, false", writing, still)
	}
	if len(drafts) != 3 || drafts[0].Body == "summary 1" || drafts[2].Title != "T" || drafts[2].Body != "summary 1" {
		t.Errorf("drafts %+v, want three growing to the summary", drafts)
	}
}

// TestPartialSummary: the title and text of a summary cut off anywhere,
// escapes included.
func TestPartialSummary(t *testing.T) {
	for _, c := range []struct{ in, title, body string }{
		{`{"transcript_summary":{"ti`, "", ""},
		{`{"transcript_summary":{"title":"周会`, "周会", ""},
		{`{"transcript_summary":{"title": "周会总结", "content": "确定了\n发布`, "周会总结", "确定了\n发布"},
		{`{"transcript_summary":{"title":"A","content":"say \"hi\`, "A", `say "hi`},
		{`{"transcript_summary":{"title":"A","content":"done"},"todo_list":["x"]}`, "A", "done"},
	} {
		if got := partialSummary(c.in); got.Title != c.title || got.Body != c.body {
			t.Errorf("%s: %q / %q, want %q / %q", c.in, got.Title, got.Body, c.title, c.body)
		}
	}
}
