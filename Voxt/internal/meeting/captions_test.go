package meeting

import (
	"context"
	"errors"
	"strings"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/llm"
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
		if line, ok := c.Tick(limit, 0); !ok || line.Text != "keep talking" {
			t.Fatalf("cut at %s: %+v", limit, line)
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
