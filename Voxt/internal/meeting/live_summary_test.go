package meeting

import (
	"context"
	"fmt"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/llm"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// promptChat answers every summary request with the same summary and
// keeps the prompts.
type promptChat struct {
	mu      sync.Mutex
	prompts []string
}

func (p *promptChat) Chat(_ context.Context, req llm.Request) (llm.Response, error) {
	p.mu.Lock()
	p.prompts = append(p.prompts, req.Messages[len(req.Messages)-1].Content)
	p.mu.Unlock()
	return llm.Response{Text: `{"transcript_summary":{"title":"T","content":"S"},"todo_list":[]}`}, nil
}

func (p *promptChat) asking(text string) int {
	p.mu.Lock()
	defer p.mu.Unlock()
	n := 0
	for _, q := range p.prompts {
		if strings.Contains(q, text) {
			n++
		}
	}
	return n
}

// TestSummaryWhileRecording: the first window of settled, corrected lines
// is summarised while the meeting records, and the summary after it asks
// only for the lines after that window; a final line inside the window
// it did not summarise sends the whole transcript again.
func TestSummaryWhileRecording(t *testing.T) {
	for _, c := range []struct {
		name  string
		extra bool
		want  int // requests that read line 0
	}{{"kept", false, 1}, {"final differs", true, 2}} {
		t.Run(c.name, func(t *testing.T) {
			text := func(i int) string { return fmt.Sprintf("line %d %s", i, strings.Repeat("x", 50)) }
			var rows []store.MeetingSegment
			var live []Segment
			fixed := map[string]string{}
			for i := range 6 {
				rows = append(rows, store.MeetingSegment{Idx: i, Source: store.SegmentMic, Speaker: "me", StartMS: int64(i) * 1000, EndMS: int64(i)*1000 + 500, Text: text(i), Final: true})
				if i < 4 {
					live = append(live, Segment{Source: SourceMic, Start: time.Duration(i) * time.Second, End: time.Duration(i)*time.Second + 500*time.Millisecond, Text: text(i)})
					fixed[text(i)] = text(i)
				}
			}
			if c.extra {
				rows = append(rows, store.MeetingSegment{Idx: 6, Source: store.SegmentMic, Speaker: "me", StartMS: 1500, EndMS: 1800, Text: "an extra line", Final: true})
			}
			m, _, _ := correctFixture(t, rows...)
			chat := &promptChat{}
			m.cfg.LLM = func(context.Context, string) (SummaryChat, error) { return chat, nil }
			m.cfg.Tuning = func() settings.MeetingTuning { return settings.MeetingTuning{SummaryWindowRunes: 200} }
			l := &livePieces{meeting: "m", all: true, tracks: map[Source]*pieceTrack{SourceMic: {segs: live, done: rateSamples(10 * time.Second)}}}
			m.cfg.livePieces = l
			m.cfg.correctOverlap = &correctionOverlap{meeting: "m", fixed: fixed}
			ctx := context.Background()
			m.summariseSettled(ctx, l)
			l.wg.Wait()
			m.summariseSettled(ctx, l) // one line left: less than a window
			l.wg.Wait()
			if len(l.windows) != 1 || len(l.windows[0].keys) != 3 {
				t.Fatalf("%d windows while recording, want one of 3 lines", len(l.windows))
			}
			if err := m.GenerateMeetingSummary(ctx, "m"); err != nil {
				t.Fatal(err)
			}
			if got := chat.asking("line 0 "); got != c.want {
				t.Errorf("%d requests read line 0, want %d", got, c.want)
			}
			if chat.asking("line 5 ") != 1 {
				t.Error("the lines after the window were not summarised once")
			}
		})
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
	chat := &promptChat{}
	m.cfg.LLM = func(context.Context, string) (SummaryChat, error) { return chat, nil }
	if err := m.GenerateMeetingSummary(context.Background(), "m"); err != nil {
		t.Fatal(err)
	}
	q := chat.prompts[0]
	if a, b, c := strings.Index(q, "first question"), strings.Index(q, "first answer"), strings.Index(q, "second question"); a < 0 || !(a < b && b < c) {
		t.Errorf("the summary read the lines out of order:\n%s", q)
	}
}
