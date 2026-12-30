package meeting

import (
	"context"
	"slices"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/llm"
	"github.com/sgl-project/sglang-omni/Voxt/internal/local"
)

type preemptSummaryChat struct{ calls int }

func (c *preemptSummaryChat) Chat(_ context.Context, req llm.Request) (llm.Response, error) {
	c.calls++
	if c.calls == 1 {
		req.OnDelta("partial")
		return llm.Response{}, local.ErrPreempted
	}
	req.OnDelta("complete")
	return llm.Response{Text: `{"transcript_summary":{"title":"Short talk","content":"They said hello.","takeaways":[],"todo_list":[]}}`}, nil
}

func TestSummaryRetriesPreemptionWithAFreshDraft(t *testing.T) {
	chat := &preemptSummaryChat{}
	var drafts []string
	summary, err := generateSummary(context.Background(), chat, "", "en", "one two", wholeMeeting, 1, 0, func(text string) {
		drafts = append(drafts, text)
	})
	if err != nil {
		t.Fatal(err)
	}
	if summary.Title != "Short talk" || summary.Body != "They said hello." {
		t.Errorf("summary = %+v", summary)
	}
	if chat.calls != 2 {
		t.Fatalf("%d calls, want one retry", chat.calls)
	}
	if !slices.Equal(drafts, []string{"partial", "", "complete"}) {
		t.Errorf("drafts = %q", drafts)
	}
}
