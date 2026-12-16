package meeting

import (
	"context"
	"path/filepath"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/llm"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store/sqlitestore"
)

// 12-16: captions had their own Start button and their own bar. They are
// one meeting's other view: the card turns them on mid-meeting (the phrase
// limit reaching tracks already running) and off, when the transcript
// translates as it did before.
func TestCaptionsTurnOnAndOffMidMeeting(t *testing.T) {
	ctx := t.Context()
	db, err := sqlitestore.Open(ctx, filepath.Join(t.TempDir(), "db"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { db.Close() })
	chat := captionChat(func(context.Context, llm.Request) (llm.Response, error) {
		return llm.Response{Text: `{"text":"Hello","translation":"你好"}`}, nil
	})
	m := NewManager(Config{Mic: &idleMic{}, Store: db.Meetings(), Dir: t.TempDir(),
		LLM:       func(context.Context, string) (SummaryChat, error) { return chat, nil },
		Settings:  func() settings.Meeting { return settings.Meeting{NoAutoSummary: true} },
		Privacy:   func() settings.Privacy { return settings.Privacy{KeepHistory: true} },
		FreeSpace: func(string) (int64, error) { return diskMinStartBytes + 1, nil }})
	id, err := m.Start(ctx, StartRequest{Mode: ModeRecording})
	if err != nil {
		t.Fatal(err)
	}
	defer m.Finish(ctx, id)
	if m.currentCaptionLimit() != 0 || m.Current().Presenting {
		t.Fatal("a meeting started as captions")
	}
	if err := m.SetPresenting(id, "zh-Hans", ""); err != nil {
		t.Fatal(err)
	}
	if s := m.Current(); !s.Presenting || s.Translate != "zh-Hans" || m.currentCaptionLimit() != 3*time.Second {
		t.Fatalf("captions on: %+v, limit %v", s, m.currentCaptionLimit())
	}
	published := make(chan Snapshot, 4)
	m.Subscribe(func(s Snapshot) {
		if len(s.Captions) > 0 {
			published <- s
		}
	})
	m.mu.Lock()
	m.queueCaption(Segment{ID: "1", Text: "hello"})
	m.mu.Unlock()
	select {
	case s := <-published:
		if s.Captions[0].Translation != "你好" {
			t.Fatalf("caption %+v", s.Captions[0])
		}
	case <-time.After(3 * time.Second):
		t.Fatal("no caption after turning captions on")
	}
	if err := m.SetPresenting(id, "", ""); err != nil {
		t.Fatal(err)
	}
	m.mu.Lock()
	captions, translator := m.captions, m.translator
	m.mu.Unlock()
	if s := m.Current(); s.Presenting || s.Translate != "" || captions != nil || translator == nil || m.currentCaptionLimit() != 0 {
		t.Fatalf("captions off: %+v, limit %v, translator %v", s, m.currentCaptionLimit(), translator != nil)
	}
}

// A stream already running takes the caption limit the card turns on, and
// with it the captions' reopening of a stream that ended.
func TestLiveTakesTheCaptionLimitNow(t *testing.T) {
	fs := &liveFakeStreamer{}
	clk := &tickingClock{t: time.Unix(0, 0)}
	var limit time.Duration
	live := Live{Clock: clk.Now, Streamer: fs, Req: asr.StreamRequest{SampleRate: 16000, Lang: "en"}, Speech: NewSpeech(16000, nil),
		LimitNow: func() time.Duration { return limit }}
	ctx := context.Background()
	if err := live.Open(ctx); err != nil {
		t.Fatal(err)
	}
	for _, want := range []time.Duration{3 * time.Second, 0} {
		limit = want
		if err := live.Push(ctx, speechPCM(100*time.Millisecond, 16000)); err != nil {
			t.Fatal(err)
		}
		if live.committer.captionLimit != want || live.ReopenEnded != (want > 0) {
			t.Fatalf("limit %v: committer %v, reopen ended %v", want, live.committer.captionLimit, live.ReopenEnded)
		}
	}
}
