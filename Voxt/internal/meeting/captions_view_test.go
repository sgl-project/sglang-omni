package meeting

import (
	"context"
	"path/filepath"
	"strings"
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

// lineChat translates each line of the prompt's body as "译:" + the line.
type lineChat struct{}

func (lineChat) Chat(_ context.Context, req llm.Request) (llm.Response, error) {
	_, body, _ := strings.Cut(req.Messages[0].Content, "\n\n")
	var out []string
	for _, line := range strings.Split(body, "\n") {
		out = append(out, "译:"+line)
	}
	return llm.Response{Text: strings.Join(out, "\n")}, nil
}

// 12-16: Live translation picked after Subtitles (or late in a meeting)
// translated only the lines that came after; the card read half its lines
// untranslated. The lines already shown are translated too.
func TestLiveTranslationTranslatesTheLinesShown(t *testing.T) {
	m, _, _ := correctFixture(t)
	m.cfg.LLM = func(context.Context, string) (SummaryChat, error) { return lineChat{}, nil }
	m.mu.Lock()
	m.id = "m"
	m.initTranslator()
	m.mu.Unlock()
	m.commitSegment(Segment{Source: SourceSystem, Text: "one"}, nil)
	m.segWrites.Wait()
	translated := make(chan struct{}, 1)
	m.Subscribe(func(s Snapshot) {
		if len(s.Segments) > 0 && s.Segments[0].Translation != "" {
			select {
			case translated <- struct{}{}:
			default:
			}
		}
	})
	if err := m.SetTranslate("m", "zh-Hans", ""); err != nil {
		t.Fatal(err)
	}
	select {
	case <-translated:
	case <-time.After(3 * time.Second):
		t.Fatalf("the line shown before was not translated: %+v", m.Current().Segments)
	}
}
