package meeting

import (
	"context"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
	"github.com/sgl-project/sglang-omni/Voxt/internal/llm"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store/sqlitestore"
)

// idleMic starts and records nothing until it is stopped.
type idleMic struct {
	mu    sync.Mutex
	stops map[string]chan struct{}
}

func (f *idleMic) Record(ctx context.Context, id string, _ proto.CaptureParams, fn func(session.AudioEvent)) (proto.CaptureResult, error) {
	stop := make(chan struct{})
	f.mu.Lock()
	if f.stops == nil {
		f.stops = map[string]chan struct{}{}
	}
	f.stops[id] = stop
	f.mu.Unlock()
	fn(session.AudioEvent{Started: &proto.CaptureStartedParams{}})
	select {
	case <-ctx.Done():
	case <-stop:
	}
	return proto.CaptureResult{}, nil
}

func (f *idleMic) Stop(_ context.Context, id string) error {
	f.mu.Lock()
	defer f.mu.Unlock()
	if stop := f.stops[id]; stop != nil {
		close(stop)
		delete(f.stops, id)
	}
	return nil
}

// The next meeting starts clean: a language changed during the last one,
// and its diagnostics, do not carry over.
func TestNextMeetingForgetsTheLastOnesLanguageAndCounts(t *testing.T) {
	ctx := context.Background()
	db, err := sqlitestore.Open(ctx, filepath.Join(t.TempDir(), "db"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { db.Close() })
	m := NewManager(Config{Mic: &idleMic{}, Store: db.Meetings(), Dir: t.TempDir(),
		Privacy:   func() settings.Privacy { return settings.Privacy{KeepHistory: true} },
		FreeSpace: func(string) (int64, error) { return diskMinStartBytes + 1, nil }})
	id, err := m.Start(ctx, StartRequest{Mode: ModeRecording})
	if err != nil {
		t.Fatal(err)
	}
	m.SetSpeechLang("zh")
	m.mu.Lock()
	m.diag.queued, m.diag.track(SourceMic).errors = 3, 2
	m.mu.Unlock()
	if err := m.Finish(ctx, id); err != nil {
		t.Fatal(err)
	}
	if _, err := m.Start(ctx, StartRequest{Mode: ModeRecording}); err != nil {
		t.Fatal(err)
	}
	if got := m.spokenLang("en"); got != "en" {
		t.Fatalf("the new meeting hears %q", got)
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.diag.queued != 0 || m.diag.track(SourceMic).errors != 0 {
		t.Fatalf("diagnostics carried over: %+v", m.diag)
	}
}

type textChat struct{}

func (textChat) Chat(context.Context, llm.Request) (llm.Response, error) {
	return llm.Response{Text: `{"text":"a","translation":"b"}`}, nil
}

// A presentation logs its diagnostics line while it records.
func TestPresentationLogsDiagnostics(t *testing.T) {
	was := captionDiagEvery
	captionDiagEvery = 10 * time.Millisecond
	t.Cleanup(func() { captionDiagEvery = was })
	ctx := context.Background()
	db, err := sqlitestore.Open(ctx, filepath.Join(t.TempDir(), "db"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { db.Close() })
	lines := make(chan string, 64)
	m := NewManager(Config{Mic: &idleMic{}, Store: db.Meetings(), Dir: t.TempDir(),
		Log: func(line string) {
			select {
			case lines <- line:
			default:
			}
		},
		LLM:       func(context.Context, string) (SummaryChat, error) { return textChat{}, nil },
		Settings:  func() settings.Meeting { return settings.Meeting{NoAutoSummary: true} },
		Privacy:   func() settings.Privacy { return settings.Privacy{KeepHistory: true} },
		FreeSpace: func(string) (int64, error) { return diskMinStartBytes + 1, nil }})
	id, err := m.Start(ctx, StartRequest{Mode: ModeRecording, CaptionTarget: "en"})
	if err != nil {
		t.Fatal(err)
	}
	defer m.Finish(ctx, id)
	deadline := time.After(3 * time.Second)
	for {
		select {
		case line := <-lines:
			if strings.Contains(line, "captions: mic[") {
				return
			}
		case <-deadline:
			t.Fatal("no diagnostics line")
		}
	}
}
