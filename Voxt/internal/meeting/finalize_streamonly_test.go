package meeting_test

import (
	"context"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/llm"
	"github.com/sgl-project/sglang-omni/Voxt/internal/meeting"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store/sqlitestore"
)

type streamOnlyStreamer struct {
	text   string
	opened chan struct{}
}

func (s *streamOnlyStreamer) Caps() asr.Caps { return asr.Caps{Stream: true} }

func (s *streamOnlyStreamer) Open(ctx context.Context, req asr.StreamRequest) (asr.Stream, error) {
	st, err := (&meetTestStreamer{text: s.text}).Open(ctx, req)
	if err == nil && s.opened != nil {
		s.opened <- struct{}{}
	}
	return st, err
}

type streamOnlyChat struct {
	mu      sync.Mutex
	prompts []string
}

func (c *streamOnlyChat) Chat(_ context.Context, req llm.Request) (llm.Response, error) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if len(req.Messages) > 0 && req.Messages[0].Role == llm.System {
		return llm.Response{Text: `[]`}, nil
	}
	if len(req.Messages) > 0 {
		c.prompts = append(c.prompts, req.Messages[len(req.Messages)-1].Content)
	}
	return llm.Response{Text: `{"transcript_summary":{"title":"Budget","content":"Discussed budget"},"todo_list":[]}`}, nil
}

func (c *streamOnlyChat) summaryPrompts() []string {
	c.mu.Lock()
	defer c.mu.Unlock()
	return append([]string(nil), c.prompts...)
}

// A meeting whose ASR streams only (ta.File == nil, e.g. Aliyun
// qwen3-asr-flash-realtime) ends on the live transcript it already wrote
// when there is one, and must not be filed as a success when there is none.
func TestMeetingEndStreamOnlyASR(t *testing.T) {
	const said = "we are discussing the quarterly budget today"
	for _, tc := range []struct {
		name, text string
		keep       bool
	}{
		{"live transcript", said, true},
		{"empty live transcript", "", false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			ctx := context.Background()
			root := t.TempDir()
			db, err := sqlitestore.Open(ctx, filepath.Join(root, "db"))
			if err != nil {
				t.Fatal(err)
			}
			t.Cleanup(func() { db.Close() })
			clk := newFakeClock(time.Unix(1_700_000_000, 0))
			streamer := &streamOnlyStreamer{text: tc.text, opened: make(chan struct{}, 4)}
			chat := &streamOnlyChat{}
			updated := make(chan struct{}, 1)
			interrupted := make(chan struct{}, 1)
			repo := db.Meetings()
			m := meeting.NewManager(meeting.Config{
				Mic: newFakeAudio(liveTestPCM(t)), System: newFakeAudio(liveTestPCM(t)),
				Store: repo, Dir: filepath.Join(root, "meetings"), Now: clk.Now,
				Privacy:  func() settings.Privacy { return settings.Privacy{KeepHistory: true} },
				Settings: func() settings.Meeting { return settings.Meeting{} },
				ASR: func(context.Context, meeting.Source) (meeting.TrackASR, error) {
					return meeting.TrackASR{Caps: streamer.Caps(), Streamer: streamer}, nil
				},
				LLM: func(context.Context, string) (meeting.SummaryChat, error) { return chat, nil },
				Updated: func(string) {
					select {
					case updated <- struct{}{}:
					default:
					}
				},
			})
			m.Subscribe(func(s meeting.Snapshot) {
				if s.State == meeting.StateInterrupted {
					select {
					case interrupted <- struct{}{}:
					default:
					}
				}
			})
			id, err := m.Start(ctx, meeting.StartRequest{Mode: meeting.ModeMeeting})
			if err != nil {
				t.Fatal(err)
			}
			for range 2 {
				select {
				case <-streamer.opened:
				case <-time.After(10 * time.Second):
					t.Fatal("streams did not open")
				}
			}
			clk.Advance(3 * time.Minute)
			if err := m.Finish(ctx, id); err != nil {
				t.Fatal(err)
			}
			outcome := "timeout"
			timer := time.NewTimer(15 * time.Second)
			defer timer.Stop()
		waitEnd:
			for {
				select {
				case <-updated:
					outcome = "updated"
					break waitEnd
				case <-interrupted:
					outcome = "interrupted"
					break waitEnd
				case <-timer.C:
					break waitEnd
				}
			}
			mt, segs, err := repo.Meeting(ctx, id)
			if err != nil {
				t.Fatal(err)
			}
			prompts := strings.Join(chat.summaryPrompts(), "\n")
			if tc.keep {
				sum, ok := meeting.ParseStoredSummary(mt.Summary)
				textKept := false
				for _, row := range segs {
					if strings.Contains(row.Text, said) {
						textKept = true
					}
				}
				if outcome != "updated" || mt.Status != store.MeetingDone || !textKept || !ok || sum.Body == "" || !strings.Contains(prompts, said) {
					t.Fatalf("stream-only meeting with live text: outcome=%s state=%s store=%s segments=%d liveKept=%t summary=%q; want done, live lines kept and a summary", outcome, m.Current().State, mt.Status, len(segs), textKept, mt.Summary)
				}
			} else {
				if outcome != "interrupted" || m.Current().State != meeting.StateInterrupted || mt.Status == store.MeetingDone || mt.Summary != "" || len(chat.summaryPrompts()) != 0 {
					t.Fatalf("stream-only meeting with empty live text: outcome=%s state=%s store=%s summary=%q summaryPrompts=%d; want interrupted with no summary", outcome, m.Current().State, mt.Status, mt.Summary, len(chat.summaryPrompts()))
				}
			}
		})
	}
}
