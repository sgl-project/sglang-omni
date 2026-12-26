package meeting

import (
	"context"
	"errors"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/llm"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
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
		switch strings.TrimSpace(strings.TrimSuffix(strings.TrimPrefix(req.Messages[len(req.Messages)-1].Content, "<input>"), "</input>")) {
		case "first":
			if strings.Contains(req.Messages[0].Content, "Target: English") {
				return llm.Response{Text: "retried"}, nil
			}
			close(blocked)
			select {
			case <-ctx.Done():
				return llm.Response{}, ctx.Err()
			case <-release:
			}
		case "partial":
			return llm.Response{}, nil
		case "failure":
			return llm.Response{}, errors.New("offline")
		case "last", "queued":
			if !strings.Contains(req.Messages[0].Content, "Target: English") {
				t.Error("new target missing")
			}
		}
		return llm.Response{Text: "你好"}, nil
	})
	var prefs settings.Settings
	prefs.Features.Translate.Prompt = "Target: {{TARGET_LANGUAGE}}"
	m := NewManager(Config{
		SpeechSettings: func() (settings.Settings, string) { return prefs, "en" },
		LLM:            func(context.Context, string) (SummaryChat, error) { return chat, nil },
	})
	m.snap = Snapshot{ID: "test", Translate: "zh-Hans", Presenting: true}
	m.id = m.snap.ID
	m.state = StateRecording
	if err := m.startCaptions(ctx); err != nil {
		t.Fatal(err)
	}
	delivered := make(chan Snapshot, 8)
	m.Subscribe(func(s Snapshot) {
		if len(s.Captions) == 5 { // once every line is queued
			delivered <- s
		}
	})
	m.queueCaption(Segment{ID: "1", Text: "first"})
	select {
	case <-blocked:
	case <-time.After(3 * time.Second):
		t.Fatal("first request not started")
	}
	m.queueCaption(Segment{ID: "queued", Text: "queued"})
	if err := m.SetTranslate("test", "en", ""); err != nil {
		t.Fatal(err)
	}
	for _, text := range []string{"partial", "failure", "last"} {
		m.queueCaption(Segment{ID: text, Text: text})
	}
	close(release)
	for i, want := range []string{"1", "1 queued", "1 queued", "1 queued", "1 queued last"} { // translated so far; every line shows at once
		select {
		case s := <-delivered:
			var translated []string
			for _, c := range s.Captions {
				if c.Translation != "" {
					translated = append(translated, c.ID)
				}
			}
			if len(s.Captions) != 5 || strings.Join(translated, " ") != want || s.CaptionMissed != (i == 2 || i == 3) || s.Captions[0].Translation != "retried" || s.Captions[4].ID != "last" {
				t.Fatalf("step %d: %+v", i, s)
			}
		case <-time.After(3 * time.Second):
			t.Fatalf("missing step %d", i)
		}
	}
	m.mu.Lock()
	d := m.diag
	m.mu.Unlock()
	if d.queued != 5 || d.published != 3 || d.returned != 5 || d.failed != 2 || d.timeouts != 0 || d.dropped != 0 || d.lastPublished.IsZero() {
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
		return llm.Response{Text: "t"}, nil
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

// Captions work with Presentation captions off: phrases of 3 s.
func TestCaptionsDefaultToThreeSeconds(t *testing.T) {
	chat := captionChat(func(context.Context, llm.Request) (llm.Response, error) { return llm.Response{}, nil })
	m := NewManager(Config{LLM: func(context.Context, string) (SummaryChat, error) { return chat, nil }})
	if err := m.startCaptions(t.Context()); err != nil {
		t.Fatal(err)
	}
	if m.captionLimit != 3*time.Second {
		t.Fatalf("limit %v", m.captionLimit)
	}
}

// Review of #5312: these three guards had no test.
func TestCaptionGuards(t *testing.T) {
	calls := 0
	chat := captionChat(func(context.Context, llm.Request) (llm.Response, error) {
		calls++
		return llm.Response{Text: `{"text":"Hi.","translation":"你好。"}`, FinishReason: llm.FinishLength}, nil
	})
	// An answer cut off by the length limit is not a caption.
	job := captionJob{id: "1", text: "hi", target: "zh-Hans", deadline: time.Now().Add(time.Second)}
	if c, ok := job.render(t.Context(), chat); ok || calls != 1 {
		t.Fatalf("a cut-off answer became %+v (calls %d)", c, calls)
	}
	// A phrase that waited past its deadline is dropped without asking: no
	// old captions replay after an outage.
	job.deadline = time.Now().Add(-time.Second)
	if _, ok := job.render(t.Context(), chat); ok || calls != 1 {
		t.Fatalf("a stale phrase was sent (calls %d)", calls)
	}
	// Each phrase gets at most 8 s, its time in the queue included.
	m := NewManager(Config{})
	m.captions = make(chan captionJob, 1)
	m.snap = Snapshot{ID: "test", Translate: "zh-Hans", Presenting: true}
	m.id = m.snap.ID
	before := time.Now()
	m.queueCaption(Segment{ID: "1", Text: "hi"})
	if got := (<-m.captions).deadline; got.Before(before.Add(maximumLiveSegment)) || got.After(time.Now().Add(maximumLiveSegment)) {
		t.Fatalf("deadline %v after queueing, want 8 s", got.Sub(before))
	}
	// Turning translation off must keep the subtitle band active.
	if err := m.SetTranslate("test", "", ""); err != nil || m.snap.Translate != "" || !m.snap.Presenting {
		t.Fatalf("could not turn translation off: %v, %q", err, m.snap.Translate)
	}
}

// The 12-16 trial: qwen3:4b answered a Chinese phrase with English in both
// fields, and the band showed English only. The source line keeps the speech.
func TestCaptionKeepsTheSourceLanguage(t *testing.T) {
	chat := captionChat(func(context.Context, llm.Request) (llm.Response, error) {
		return llm.Response{Text: "I want to ask about the plugin you mentioned."}, nil
	})
	job := captionJob{id: "1", text: "我想问一下，你说的那个插件，", target: "en", deadline: time.Now().Add(time.Second)}
	c, ok := job.render(t.Context(), chat)
	if !ok || c.Text != job.text || c.Translation != "I want to ask about the plugin you mentioned." {
		t.Fatalf("caption %+v, ok %v", c, ok)
	}
}
