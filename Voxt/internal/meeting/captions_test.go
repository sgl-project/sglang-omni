package meeting

import (
	"context"
	"errors"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/llm"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store/sqlitestore"
)

type captionChat func(context.Context, llm.Request) (llm.Response, error)

func (f captionChat) Chat(ctx context.Context, req llm.Request) (llm.Response, error) {
	return f(ctx, req)
}

func TestCaptionLimits(t *testing.T) {
	for _, limit := range []time.Duration{3 * time.Second, 5 * time.Second, 8 * time.Second} {
		c := Committer{captionLimit: limit}
		c.Partial("keep talking.")
		if _, ok := c.Tick(limit-time.Millisecond, 0); ok {
			t.Fatal("cut early", limit)
		}
		// Without punctuation the cut waits up to twice the limit, within the 8 s cap.
		hard := min(2*limit, max(limit, maximumLiveSegment))
		if _, ok := c.Tick(hard-time.Millisecond, 0); ok && hard > limit {
			t.Fatal("cut mid-clause before the hard limit", limit)
		}
		if line, ok := c.Tick(hard, 0); !ok || line.Text != "keep talking" {
			t.Fatalf("cut at %s: %+v", hard, line)
		}
	}
	c := Cutter{captionLimit: 3 * time.Second}
	if got := c.Push(synthPCM(3100, true)); len(got) != 1 || got[0].End > 3*time.Second {
		t.Fatalf("file-mode cut: %d utterances", len(got))
	}
}

func TestCaptionQueue(t *testing.T) {
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	blocked := make(chan struct{})
	release := make(chan struct{})
	chat := captionChat(func(ctx context.Context, req llm.Request) (llm.Response, error) {
		switch req.Messages[1].Content {
		case "first":
			close(blocked)
			select {
			case <-ctx.Done():
				return llm.Response{}, ctx.Err()
			case <-release:
			}
		case "partial":
			return llm.Response{Text: `{"text":"incomplete"}`}, nil
		case "failure":
			return llm.Response{}, errors.New("offline")
		case "last":
			if !strings.Contains(req.Messages[0].Content, "English") {
				t.Error("new target missing")
			}
		}
		return llm.Response{Text: `{"text":"Hello","translation":"你好"}`}, nil
	})
	m := NewManager(Config{LLM: func(context.Context, string) (SummaryChat, error) { return chat, nil }})
	m.snap = Snapshot{ID: "test", Translate: "zh-Hans", Presenting: true}
	m.id = m.snap.ID
	m.state = StateRecording
	if err := m.startCaptions(ctx); err != nil {
		t.Fatal(err)
	}
	delivered := make(chan Snapshot, 8)
	m.Subscribe(func(s Snapshot) {
		if s.CaptionMissed || len(s.Captions) > 0 {
			delivered <- s
		}
	})
	m.queueCaption(Segment{ID: "1", Text: "first"})
	select {
	case <-blocked:
	case <-time.After(3 * time.Second):
		t.Fatal("first request not started")
	}
	if err := m.SetTranslate("test", "en", ""); err != nil {
		t.Fatal(err)
	}
	for _, text := range []string{"partial", "failure", "last"} {
		m.queueCaption(Segment{ID: text, Text: text})
	}
	close(release)
	for i, want := range []int{1, 1, 1, 2} {
		select {
		case s := <-delivered:
			if len(s.Captions) != want || s.CaptionMissed != (i == 1 || i == 2) || s.Captions[0].ID != "1" || want == 2 && s.Captions[1].ID != "last" {
				t.Fatalf("step %d: %+v", i, s)
			}
		case <-time.After(3 * time.Second):
			t.Fatalf("missing step %d", i)
		}
	}
	m.mu.Lock()
	d := m.diag
	m.mu.Unlock()
	if d.queued != 4 || d.published != 2 || d.returned != 4 || d.failed != 2 || d.timeouts != 0 || d.dropped != 0 || d.lastPublished.IsZero() {
		t.Fatalf("diagnostics counted %+v", d)
	}
}

func TestCaptionUnavailable(t *testing.T) {
	m := NewManager(Config{Dir: t.TempDir()})
	if _, err := m.Start(t.Context(), StartRequest{CaptionTarget: "en"}); !errors.Is(err, ErrCaptionModel) || m.Current().State.Active() {
		t.Fatalf("start without model: %v, state: %s", err, m.Current().State)
	}
	m.captions = make(chan captionJob, 1)
	m.queueCaption(Segment{ID: "a"})
	m.queueCaption(Segment{ID: "b"})
	if !m.snap.CaptionMissed || (<-m.captions).id != "a" {
		t.Fatal("overload lost the pending caption without warning")
	}
	if m.diag.queued != 1 || m.diag.dropped != 1 {
		t.Fatalf("diagnostics counted %+v", m.diag)
	}
}

// A talk past 200 captions keeps the latest 200, newest last: the overlay follows the end.
func TestCaptionsKeepTheLatestPastTheLimit(t *testing.T) {
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	chat := captionChat(func(_ context.Context, req llm.Request) (llm.Response, error) {
		return llm.Response{Text: `{"text":"` + req.Messages[1].Content + `","translation":"t"}`}, nil
	})
	m := NewManager(Config{LLM: func(context.Context, string) (SummaryChat, error) { return chat, nil }})
	m.snap = Snapshot{ID: "test", Translate: "en", Presenting: true}
	m.id, m.state = m.snap.ID, StateRecording
	if err := m.startCaptions(ctx); err != nil {
		t.Fatal(err)
	}
	published := make(chan string, maxSnapshotSegments+8)
	m.Subscribe(func(s Snapshot) {
		if n := len(s.Captions); n > 0 {
			published <- s.Captions[n-1].ID
		}
	})
	const total = maxSnapshotSegments + 5
	for i := range total {
		id := strconv.Itoa(i)
		m.mu.Lock()
		m.queueCaption(Segment{ID: id, Text: "line " + id})
		m.mu.Unlock()
		for last := ""; last != id; {
			select {
			case last = <-published:
			case <-time.After(3 * time.Second):
				t.Fatalf("caption %d not published", i)
			}
		}
	}
	s := m.Current()
	if len(s.Captions) != maxSnapshotSegments || s.Captions[0].ID != "5" || s.Captions[len(s.Captions)-1].ID != strconv.Itoa(total-1) {
		t.Fatalf("kept %d captions, %s to %s", len(s.Captions), s.Captions[0].ID, s.Captions[len(s.Captions)-1].ID)
	}
	m.mu.Lock()
	d := m.diag
	m.mu.Unlock()
	if d.published != total || d.dropped != 0 {
		t.Fatalf("diagnostics: %+v", d)
	}
}

// Captions are a view of the meeting: the card turns them on mid-meeting
// (the 3 s phrase limit reaching tracks already running) and off again,
// when the transcript goes on translating.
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
	if s := m.Current(); !s.Presenting || s.Translate != "zh-Hans" || m.currentCaptionLimit() != defaultCaptionSeconds*time.Second {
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
	if s := m.Current(); s.Presenting || s.Translate != "zh-Hans" || captions != nil || translator == nil || m.currentCaptionLimit() != 0 {
		t.Fatalf("captions off: %+v, limit %v, translator %v", s, m.currentCaptionLimit(), translator != nil)
	}
}
