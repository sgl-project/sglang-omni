package meeting_test

import (
	"context"
	"os"
	"path/filepath"
	"slices"
	"sync"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/meeting"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store/sqlitestore"
)

// heardHints is a speech model that keeps the hot words and the prompt of
// every request and signals heard, when set, on each one.
type heardHints struct {
	meetTestStreamer
	mu    sync.Mutex
	hints [][]string
	// prompts is each request's free-text prompt, in turn.
	prompts []string
	heard   chan struct{}
	text    string
}

func (h *heardHints) keep(hints []string, prompt string) {
	h.mu.Lock()
	h.hints = append(h.hints, hints)
	h.prompts = append(h.prompts, prompt)
	h.mu.Unlock()
	select {
	case h.heard <- struct{}{}:
	default:
	}
}

func (h *heardHints) got() [][]string {
	h.mu.Lock()
	defer h.mu.Unlock()
	return slices.Clone(h.hints)
}

func (h *heardHints) Open(ctx context.Context, req asr.StreamRequest) (asr.Stream, error) {
	h.keep(req.Hints, req.Prompt)
	return h.meetTestStreamer.Open(ctx, req)
}

func (h *heardHints) Transcribe(_ context.Context, req asr.FileRequest) (asr.Result, error) {
	h.keep(req.Hints, req.Prompt)
	text := h.text
	if text == "" {
		text = "heard"
	}
	return asr.Result{Text: text}, nil
}

func TestMeetingLiveFileChineseScript(t *testing.T) {
	ctx := context.Background()
	dir := t.TempDir()
	db, err := sqlitestore.Open(ctx, filepath.Join(dir, "db"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { db.Close() })
	h := &heardHints{heard: make(chan struct{}, 1), text: "我們今天討論會議轉寫。"}
	m := meeting.NewManager(meeting.Config{
		Mic:       newFakeAudio(liveTestPCM(t)),
		Store:     db.Meetings(),
		Dir:       filepath.Join(dir, "meetings"),
		Privacy:   func() settings.Privacy { return settings.Privacy{KeepHistory: true} },
		Settings:  func() settings.Meeting { return settings.Meeting{NoFinalPass: true, NoAutoSummary: true} },
		FreeSpace: func(string) (int64, error) { return meeting.DiskMinStartBytes() + 1, nil },
		ASR: func(context.Context, meeting.Source) (meeting.TrackASR, error) {
			return meeting.TrackASR{Caps: asr.Caps{File: true}, File: h, Lang: "zh-Hans"}, nil
		},
	})
	id, err := m.Start(ctx, meeting.StartRequest{Mode: meeting.ModeRecording})
	if err != nil {
		t.Fatal(err)
	}
	select {
	case <-h.heard:
	case <-time.After(10 * time.Second):
		t.Fatal("the speech model got no live request")
	}
	if err := m.Finish(ctx, id); err != nil {
		t.Fatal(err)
	}
	_, segs, err := db.Meetings().Meeting(ctx, id)
	if err != nil {
		t.Fatal(err)
	}
	if len(segs) != 1 || segs[0].Text != "我们今天讨论会议转写。" {
		t.Fatalf("segments %+v", segs)
	}
}

// TestMeetingSendsHotWords: the hot words of a meeting's speech setup (the
// personal dictionary's) go with every request to the speech model: the
// live stream, the live transcription of a model without streaming, and
// the transcription after the meeting.
func TestMeetingSendsHotWords(t *testing.T) {
	want := []string{"SGLang", "Voxt"}
	ctx := context.Background()
	check := func(t *testing.T, h *heardHints) {
		t.Helper()
		got := h.got()
		if len(got) == 0 {
			t.Fatal("the speech model got no request")
		}
		for i, hints := range got {
			if !slices.Equal(hints, want) {
				t.Errorf("request %d: hot words %q, want %q", i, hints, want)
			}
		}
	}
	live := func(t *testing.T, h *heardHints, ta meeting.TrackASR) {
		h.heard = make(chan struct{}, 1)
		dir := t.TempDir()
		s, err := sqlitestore.Open(ctx, filepath.Join(dir, "db"))
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { s.Close() })
		m := meeting.NewManager(meeting.Config{
			Mic:       newFakeAudio(liveTestPCM(t)),
			Store:     s.Meetings(),
			Dir:       filepath.Join(dir, "meetings"),
			Privacy:   func() settings.Privacy { return settings.Privacy{KeepHistory: true} },
			Settings:  func() settings.Meeting { return settings.Meeting{NoFinalPass: true, NoAutoSummary: true} },
			FreeSpace: func(string) (int64, error) { return meeting.DiskMinStartBytes() + 1, nil },
			ASR:       func(context.Context, meeting.Source) (meeting.TrackASR, error) { return ta, nil },
		})
		id, err := m.Start(ctx, meeting.StartRequest{Mode: meeting.ModeRecording})
		if err != nil {
			t.Fatal(err)
		}
		select {
		case <-h.heard:
		case <-time.After(10 * time.Second):
			t.Fatal("the speech model got no live request before Finish")
		}
		if err := m.Finish(ctx, id); err != nil {
			t.Fatal(err)
		}
		// It ended at once with hardly a word heard: it asks, and the
		// user keeps it.
		if err := m.Save(ctx, id); err != nil {
			t.Fatal(err)
		}
		mt, _, err := s.Meetings().Meeting(ctx, id)
		if err != nil {
			t.Fatal(err)
		}
		if mt.Status != store.MeetingDone {
			t.Fatalf("meeting status = %s, want %s", mt.Status, store.MeetingDone)
		}
		check(t, h)
	}
	t.Run("live stream", func(t *testing.T) {
		h := &heardHints{meetTestStreamer: meetTestStreamer{text: "hello"}}
		live(t, h, meeting.TrackASR{Caps: asr.Caps{Stream: true}, Streamer: h, Hints: want, StreamReq: asr.StreamRequest{Hints: want}})
	})
	t.Run("live without streaming", func(t *testing.T) {
		h := &heardHints{}
		live(t, h, meeting.TrackASR{Caps: asr.Caps{File: true}, File: h, Hints: want, StreamReq: asr.StreamRequest{Hints: want}})
	})
	t.Run("after the meeting", func(t *testing.T) {
		root := t.TempDir()
		db, err := sqlitestore.Open(ctx, filepath.Join(root, "db"))
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { db.Close() })
		meetDir := filepath.Join(root, "meetings", "m1")
		if err := os.MkdirAll(meetDir, 0o755); err != nil {
			t.Fatal(err)
		}
		writeWAV(t, meetDir, "mic.wav", tonePCM(rateSamples(2*time.Second)))
		created, err := db.Meetings().CreateMeeting(ctx, store.Meeting{
			ID: "m1", CreatedAt: time.Now(), Status: store.MeetingDone, Mode: store.MeetingModeRecording, Audio: "m1", DurationMS: 2000,
		})
		if err != nil {
			t.Fatal(err)
		}
		h := &heardHints{}
		cfg := meeting.Config{
			Store:    db.Meetings(),
			Dir:      filepath.Join(root, "meetings"),
			Settings: func() settings.Meeting { return settings.Meeting{} },
			Privacy:  func() settings.Privacy { return settings.Privacy{KeepHistory: true} },
			ASR: func(context.Context, meeting.Source) (meeting.TrackASR, error) {
				return meeting.TrackASR{Caps: asr.Caps{File: true}, File: h, Hints: want}, nil
			},
		}
		if err := meeting.FinalizePass(ctx, cfg, created, nil); err != nil {
			t.Fatal(err)
		}
		check(t, h)
	})
}

// TestMeetingSendsOwnContext: the context the user wrote for one meeting
// goes to the speech model after the global speech context, while the
// meeting records and when it is transcribed again; an edit after the
// meeting reaches the next Reprocess; a meeting without one, and a model
// that takes no prompt, get the request they got before.
func TestMeetingSendsOwnContext(t *testing.T) {
	ctx := context.Background()
	const global, own = "I work on LLM serving.", "Roadmap review with Priya"
	prompts := func(h *heardHints) []string {
		h.mu.Lock()
		defer h.mu.Unlock()
		return slices.Compact(slices.Clone(h.prompts))
	}
	live := func(t *testing.T, caps asr.Caps, own string) []string {
		dir := t.TempDir()
		s, err := sqlitestore.Open(ctx, filepath.Join(dir, "db"))
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { s.Close() })
		h := &heardHints{meetTestStreamer: meetTestStreamer{text: "hello"}, heard: make(chan struct{}, 1)}
		m := meeting.NewManager(meeting.Config{
			Mic:       newFakeAudio(liveTestPCM(t)),
			Store:     s.Meetings(),
			Dir:       filepath.Join(dir, "meetings"),
			Privacy:   func() settings.Privacy { return settings.Privacy{KeepHistory: true} },
			Settings:  func() settings.Meeting { return settings.Meeting{NoFinalPass: true, NoAutoSummary: true} },
			FreeSpace: func(string) (int64, error) { return meeting.DiskMinStartBytes() + 1, nil },
			ASR: func(context.Context, meeting.Source) (meeting.TrackASR, error) {
				return meeting.TrackASR{Caps: caps, Streamer: h, Prompt: global, StreamReq: asr.StreamRequest{Prompt: global}}, nil
			},
		})
		id, err := m.Start(ctx, meeting.StartRequest{Mode: meeting.ModeRecording, Context: own})
		if err != nil {
			t.Fatal(err)
		}
		select {
		case <-h.heard:
		case <-time.After(10 * time.Second):
			t.Fatal("the speech model got no live request before Finish")
		}
		if err := m.Finish(ctx, id); err != nil {
			t.Fatal(err)
		}
		if mt, _, err := s.Meetings().Meeting(ctx, id); err != nil || mt.Context != own {
			t.Fatalf("the meeting's stored context %q, error %v; want %q", mt.Context, err, own)
		}
		return prompts(h)
	}
	taking := asr.Caps{Stream: true, Prompt: true}
	if got := live(t, taking, own); !slices.Equal(got, []string{global + "\n\n" + own}) {
		t.Errorf("live prompts %q, want the global context, a blank line, the meeting's", got)
	}
	if got := live(t, taking, ""); !slices.Equal(got, []string{global}) {
		t.Errorf("live prompts without a context of its own %q, want %q unchanged", got, global)
	}
	if got := live(t, asr.Caps{Stream: true}, own); !slices.Equal(got, []string{global}) {
		t.Errorf("live prompts of a model that takes none %q, want %q unchanged", got, global)
	}

	root := t.TempDir()
	db, err := sqlitestore.Open(ctx, filepath.Join(root, "db"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { db.Close() })
	meetDir := filepath.Join(root, "meetings", "m1")
	if err := os.MkdirAll(meetDir, 0o755); err != nil {
		t.Fatal(err)
	}
	writeWAV(t, meetDir, "mic.wav", tonePCM(rateSamples(2*time.Second)))
	if _, err := db.Meetings().CreateMeeting(ctx, store.Meeting{
		ID: "m1", CreatedAt: time.Now(), Status: store.MeetingDone, Mode: store.MeetingModeRecording, Audio: "m1", DurationMS: 2000, Context: own,
	}); err != nil {
		t.Fatal(err)
	}
	h := &heardHints{}
	m := meeting.NewManager(meeting.Config{
		Store:     db.Meetings(),
		Dir:       filepath.Join(root, "meetings"),
		Settings:  func() settings.Meeting { return settings.Meeting{NoAutoSummary: true} },
		Privacy:   func() settings.Privacy { return settings.Privacy{KeepHistory: true} },
		FreeSpace: func(string) (int64, error) { return meeting.DiskMinStartBytes() + 1, nil },
		ASR: func(context.Context, meeting.Source) (meeting.TrackASR, error) {
			return meeting.TrackASR{Caps: asr.Caps{File: true, Prompt: true}, File: h, Prompt: global}, nil
		},
	})
	if err := m.Reprocess(ctx, "m1"); err != nil {
		t.Fatal(err)
	}
	if err := db.Meetings().SetMeetingContext(ctx, "m1", "Budget, Q3"); err != nil {
		t.Fatal(err)
	}
	if err := m.Reprocess(ctx, "m1"); err != nil {
		t.Fatal(err)
	}
	if got, want := prompts(h), []string{global + "\n\n" + own, global + "\n\nBudget, Q3"}; !slices.Equal(got, want) {
		t.Errorf("prompts of two Reprocess runs, the context edited between them: %q, want %q", got, want)
	}
}
