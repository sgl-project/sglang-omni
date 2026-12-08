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

// peakChat counts how many of its requests run at once: a request stays
// until want of them do (one that waits 2 s in vain lets them all go, and
// the peak then fails the test). A summary request answers with a summary.
type peakChat struct {
	mu        sync.Mutex
	now, peak int
	n, want   int
	once      sync.Once
	full      chan struct{}
}

func newPeakChat(want int) *peakChat { return &peakChat{want: want, full: make(chan struct{})} }

func (p *peakChat) Chat(_ context.Context, req llm.Request) (llm.Response, error) {
	p.mu.Lock()
	p.now++
	p.n++
	p.peak = max(p.peak, p.now)
	if p.now >= p.want {
		p.once.Do(func() { close(p.full) })
	}
	p.mu.Unlock()
	select {
	case <-p.full:
	case <-time.After(2 * time.Second):
		p.once.Do(func() { close(p.full) })
	}
	p.mu.Lock()
	p.now--
	p.mu.Unlock()
	if req.Messages[0].Role == llm.System {
		return llm.Response{Text: "[]"}, nil
	}
	return llm.Response{Text: `{"transcript_summary":{"title":"Box","content":"Box ships."},"todo_list":[]}`}, nil
}

// TestCorrectionBatchesTogether: with each batch alone
// (settings.CleanTuning.SeparateParts), a remote model gets as many
// correction batches at once as a dictation's parts; as turns, and with a
// model on this Mac, one at a time.
func TestCorrectionBatchesTogether(t *testing.T) {
	for _, c := range []struct {
		name            string
		local, separate bool
		want            int
	}{{"remote", false, true, 3}, {"remote as turns", false, false, 1}, {"on this Mac", true, true, 1}} {
		t.Run(c.name, func(t *testing.T) {
			var segs []store.MeetingSegment
			for i := range 6 {
				segs = append(segs, store.MeetingSegment{Idx: i, Source: store.SegmentMic, Text: fmt.Sprintf("Box %d", i)})
			}
			m, _, _ := correctFixture(t, segs...)
			chat := newPeakChat(c.want)
			m.cfg.LLM = func(context.Context, string) (SummaryChat, error) { return chat, nil }
			m.cfg.LLMIsLocal = func(string) bool { return c.local }
			m.cfg.Tuning = func() settings.MeetingTuning { return settings.MeetingTuning{} }
			m.cfg.Clean = func() settings.CleanTuning {
				return settings.CleanTuning{PartWords: 2, PartsTogether: 3, SeparateParts: c.separate}
			}
			if err := m.CorrectTranscript(context.Background(), "m"); err != nil {
				t.Fatal(err)
			}
			if chat.n != 6 || chat.peak != c.want {
				t.Errorf("%d requests, %d at once; want 6, %d at once", chat.n, chat.peak, c.want)
			}
		})
	}
}

// TestSummaryWindowsTogether: a long transcript's summary windows are
// asked together at a time; one at a time without the setting.
func TestSummaryWindowsTogether(t *testing.T) {
	transcript := strings.TrimSpace(strings.Repeat("Box ships today and the team agrees on it.\n", 200)) // 1800 words
	for _, together := range []int{1, 3} {
		chat := newPeakChat(together)
		if _, err := generateSummary(context.Background(), chat, "", "en", transcript, 500, together, 0, nil); err != nil {
			t.Fatal(err)
		}
		if chat.peak != together {
			t.Errorf("together %d: %d at once over %d requests", together, chat.peak, chat.n)
		}
	}
}
