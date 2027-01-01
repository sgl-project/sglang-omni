package meeting

import (
	"context"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/llm"
)

func TestParseSummaryTakeawaysAndBackwardCompat(t *testing.T) {
	// New schema with transcript_summary.summary + takeaways + todo_list
	rawNew := `{"transcript_summary":{"title":"Pricing Review","summary":"Team reviewed Q3 tiers.","takeaways":["Pro tier set at $29","Launch moved to May 15","Pro tier set at $29"]},"todo_list":["Update pricing page"]}`
	s, err := ParseSummary(rawNew)
	if err != nil {
		t.Fatalf("ParseSummary new schema: %v", err)
	}
	if s.Title != "Pricing Review" || s.Body != "Team reviewed Q3 tiers." {
		t.Fatalf("unexpected title/body: %+v", s)
	}
	if !slices.Equal(s.Takeaways, []string{"Pro tier set at $29", "Launch moved to May 15"}) {
		t.Fatalf("unexpected takeaways: %#v", s.Takeaways)
	}
	if !slices.Equal(s.Todos, []string{"Update pricing page"}) {
		t.Fatalf("unexpected todos: %#v", s.Todos)
	}

	// Stored JSON round-trip preserves Takeaways
	encoded, err := s.EncodeJSON()
	if err != nil {
		t.Fatalf("EncodeJSON: %v", err)
	}
	decoded, ok := ParseStoredSummary(encoded)
	if !ok {
		t.Fatalf("ParseStoredSummary failed: %q", encoded)
	}
	if !slices.Equal(decoded.Takeaways, s.Takeaways) || decoded.Body != s.Body || decoded.Title != s.Title {
		t.Fatalf("round-trip mismatch: got %+v want %+v", decoded, s)
	}

	// Legacy stored JSON without takeaways still parses cleanly
	legacyStored := `{"title":"Old","body":"Legacy body","todos":["Do x"],"generated_at":1700000000000}`
	legacy, ok := ParseStoredSummary(legacyStored)
	if !ok || legacy.Title != "Old" || legacy.Body != "Legacy body" || len(legacy.Takeaways) != 0 {
		t.Fatalf("legacy stored parse failed: %+v", legacy)
	}
}

func TestPartialSummaryExtractsSummaryTakeawaysAndTodos(t *testing.T) {
	raw := `{"transcript_summary":{"title":"产品评审","summary":"讨论了新版定价策略。","takeaways":["确认基础版免费","专业版下周五上`
	got := partialSummary(raw)
	if got.Title != "产品评审" {
		t.Fatalf("title = %q", got.Title)
	}
	if got.Body != "讨论了新版定价策略。" {
		t.Fatalf("body = %q", got.Body)
	}
	if !slices.Equal(got.Takeaways, []string{"确认基础版免费", "专业版下周五上"}) {
		t.Fatalf("takeaways = %#v", got.Takeaways)
	}

	rawWithTodos := `{"transcript_summary":{"title":"Sync","summary":"Short recap.","takeaways":["Decision A"]},"todo_list":["Alice sends doc","Bob reviews PR`
	got2 := partialSummary(rawWithTodos)
	if !slices.Equal(got2.Takeaways, []string{"Decision A"}) {
		t.Fatalf("takeaways = %#v", got2.Takeaways)
	}
	if !slices.Equal(got2.Todos, []string{"Alice sends doc", "Bob reviews PR"}) {
		t.Fatalf("todos = %#v", got2.Todos)
	}
}

func TestSummarizeOptionsTemplateIDInstructionNotesAndOnDraft(t *testing.T) {
	var capturedPrompt string
	chat := &capturingStreamChat{
		chunks: []string{
			`{"transcript_summary":{"title":"Q3 `,
			`Pricing","summary":"Agreed on enterprise pricing.","takeaways":["Annual discount capped at 15%","Legal review needed"]},"todo_list":["Send quote by Friday"]}`,
		},
		onReq: func(req llm.Request) {
			capturedPrompt = req.Messages[len(req.Messages)-1].Content
		},
	}

	segs := []Segment{
		{Speaker: "s1", Start: 5 * time.Second, End: 12 * time.Second, Text: "Welcome everyone."},
		{Speaker: "s2", Start: 75 * time.Second, End: 84 * time.Second, Text: "Let's cap the enterprise discount at 15 percent."},
		{Speaker: "s1", Start: 150 * time.Second, End: 160 * time.Second, Text: "See you next week."},
	}
	notes := []SessionNote{
		{TimestampMS: 80_000, Kind: "bookmark"},
		{TimestampMS: 82_000, Kind: "note", Text: "Verify enterprise discount cap with CFO"},
	}

	var drafts []Summary
	sum, err := Summarize(context.Background(), chat, SummarizeOptions{
		TemplateID:   "executive",
		Instruction:  "focus on pricing & deadlines",
		Notes:        notes,
		Segments:     segs,
		SpeakerNames: map[string]string{"s1": "Alice", "s2": "Bob"},
		MainLanguage: "English",
		Duration:     3 * time.Minute,
		OnDraft: func(d Summary) {
			drafts = append(drafts, d)
		},
	})
	if err != nil {
		t.Fatalf("Summarize: %v", err)
	}

	// Bookmark at 01:20 (80s) annotates nearby segment (75-84s) with [★ Marked at 01:20], not distant segments
	if !strings.Contains(capturedPrompt, "[★ Marked at 01:20]") {
		t.Fatalf("expected bookmark marker in prompt:\n%s", capturedPrompt)
	}
	for _, line := range strings.Split(capturedPrompt, "\n") {
		if strings.Contains(line, "Welcome everyone.") && strings.Contains(line, "[★ Marked") {
			t.Fatalf("distant early segment should not be annotated: %q", line)
		}
		if strings.Contains(line, "See you next week.") && strings.Contains(line, "[★ Marked") {
			t.Fatalf("distant late segment should not be annotated: %q", line)
		}
		if strings.Contains(line, "cap the enterprise discount") && !strings.Contains(line, "[★ Marked at 01:20]") {
			t.Fatalf("nearby segment missing bookmark marker: %q", line)
		}
	}

	// Typed note injected BEFORE Transcript:
	noteIdx := strings.Index(capturedPrompt, "Verify enterprise discount cap with CFO")
	txIdx := strings.Index(capturedPrompt, "Transcript:\n")
	if noteIdx < 0 || txIdx < 0 || noteIdx > txIdx {
		t.Fatalf("expected typed live note before Transcript: (noteIdx=%d, txIdx=%d)\n%s", noteIdx, txIdx, capturedPrompt)
	}

	// TemplateID executive guidance + Instruction steering present
	if !strings.Contains(strings.ToLower(capturedPrompt), "executive") {
		t.Fatalf("expected executive template guidance in prompt:\n%s", capturedPrompt)
	}
	if !strings.Contains(capturedPrompt, "Additional steering instructions") || !strings.Contains(capturedPrompt, "focus on pricing & deadlines") {
		t.Fatalf("expected steering instruction in prompt:\n%s", capturedPrompt)
	}

	// Schema uses transcript_summary.summary and transcript_summary.takeaways
	if !strings.Contains(capturedPrompt, `"summary"`) || !strings.Contains(capturedPrompt, `"takeaways"`) {
		t.Fatalf("expected updated schema with summary and takeaways:\n%s", capturedPrompt)
	}

	// OnDraft received incremental drafts
	if len(drafts) < 2 {
		t.Fatalf("expected >= 2 drafts, got %d: %+v", len(drafts), drafts)
	}
	if drafts[0].Title != "Q3 " || drafts[len(drafts)-1].Title != "Q3 Pricing" {
		t.Fatalf("unexpected draft progression: %+v", drafts)
	}
	if len(sum.Takeaways) != 2 || len(sum.Todos) != 1 {
		t.Fatalf("unexpected final summary: %+v", sum)
	}
}

func TestAllBuiltInTemplateIDsProduceDistinctGuidance(t *testing.T) {
	ids := []string{"default", "executive", "detailed", "one_on_one", "actions"}
	seen := map[string]string{}
	for _, id := range ids {
		p := RenderSummaryPromptWithOptions("", "English", "Alice：hello", 1200, id, "", nil)
		if !strings.Contains(p, `"takeaways"`) || !strings.Contains(p, `"todo_list"`) {
			t.Fatalf("template %q missing JSON schema", id)
		}
		if prev, dup := seen[p]; dup {
			t.Fatalf("template %q produced identical prompt to %q", id, prev)
		}
		seen[p] = id
	}
}

func TestFormatMultiSessionTranscript(t *testing.T) {
	record, dur, notes := FormatMultiSessionTranscript([]SummarySource{
		{
			ID:         "rec-1",
			Title:      "Kickoff",
			DateLabel:  "Dec 21 10:00",
			DurationMS: 65_000,
			Segments: []Segment{
				{Speaker: "s1", Start: 0, End: 5 * time.Second, Text: "We start phase two today."},
			},
			SpeakerNames: map[string]string{"s1": "Alice"},
			Notes:        []SessionNote{{TimestampMS: 3_000, Kind: "note", Text: "Confirm schema"}},
		},
		{
			ID:         "rec-2",
			Title:      "Follow-up",
			DateLabel:  "Dec 21 14:00",
			DurationMS: 45_000,
			Transcript: "Shipped the SQLite migration and tested multi-session summaries.",
			Notes:      []SessionNote{{TimestampMS: 10_000, Kind: "note", Text: "Push Build 116"}},
		},
	})
	if dur != 110*time.Second {
		t.Fatalf("expected 110s duration, got %v", dur)
	}
	if !strings.Contains(record, "=== Session 1: Kickoff (Dec 21 10:00, 01:05) ===") {
		t.Fatalf("missing Session 1 header:\n%s", record)
	}
	if !strings.Contains(record, "Alice：We start phase two today.") {
		t.Fatalf("missing Session 1 speaker line:\n%s", record)
	}
	if !strings.Contains(record, "=== Session 2: Follow-up (Dec 21 14:00, 00:45) ===") {
		t.Fatalf("missing Session 2 header:\n%s", record)
	}
	if len(notes) != 2 || notes[0].Text != "[Session 1] Confirm schema" || notes[1].Text != "[Session 2] Push Build 116" {
		t.Fatalf("unexpected scoped notes: %+v", notes)
	}
}

type capturingStreamChat struct {
	chunks []string
	onReq  func(llm.Request)
}

func (c *capturingStreamChat) Chat(_ context.Context, req llm.Request) (llm.Response, error) {
	if c.onReq != nil {
		c.onReq(req)
	}
	var full strings.Builder
	for _, ch := range c.chunks {
		full.WriteString(ch)
		if req.OnDelta != nil {
			req.OnDelta(ch)
		}
	}
	return llm.Response{Text: full.String()}, nil
}
