package meeting_test

import (
	"context"
	"os"
	"path/filepath"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
	"github.com/sgl-project/sglang-omni/Voxt/internal/meeting"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store/sqlitestore"
)

func TestDiskTooLowAtStart(t *testing.T) {
	ctx := context.Background()
	dir := t.TempDir()
	s, err := sqlitestore.Open(ctx, filepath.Join(dir, "db"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { s.Close() })
	m := meeting.NewManager(meeting.Config{
		Mic:   newFakeAudio(nil),
		Store: s.Meetings(),
		Dir:   filepath.Join(dir, "meetings"),
		FreeSpace: func(string) (int64, error) {
			return meeting.DiskMinStartBytes() - 1, nil
		},
	})
	if _, err := m.Start(ctx, meeting.StartRequest{Mode: meeting.ModeRecording}); err == nil {
		t.Fatal("expected disk error")
	}
}

func TestAskingDiscardDeletesRow(t *testing.T) {
	ctx := context.Background()
	dir := t.TempDir()
	s, err := sqlitestore.Open(ctx, filepath.Join(dir, "db"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { s.Close() })
	m := meeting.NewManager(meeting.Config{
		Mic:     newFakeAudio([]byte{1}),
		Store:   s.Meetings(),
		Dir:     filepath.Join(dir, "meetings"),
		Privacy: func() settings.Privacy { return settings.Privacy{KeepHistory: false} },
		FreeSpace: func(string) (int64, error) {
			return meeting.DiskMinStartBytes() + 1, nil
		},
	})
	id, err := m.Start(ctx, meeting.StartRequest{Mode: meeting.ModeRecording})
	if err != nil {
		t.Fatal(err)
	}
	if err := m.Finish(ctx, id); err != nil {
		t.Fatal(err)
	}
	if m.Current().State != meeting.StateAsking {
		t.Fatalf("state %s", m.Current().State)
	}
	if err := m.Discard(ctx, id); err != nil {
		t.Fatal(err)
	}
	list, err := s.Meetings().ListMeetings(ctx, store.MeetingQuery{})
	if err != nil {
		t.Fatal(err)
	}
	if len(list) != 0 {
		t.Fatalf("rows left: %d", len(list))
	}
}

func TestSetModeAddsMicTrack(t *testing.T) {
	m, ctx, clk, _ := testManager(t, []byte{9}, []byte{8}, false)
	id, err := m.Start(ctx, meeting.StartRequest{Mode: meeting.ModeSubtitles})
	if err != nil {
		t.Fatal(err)
	}
	clk.Advance(2 * time.Second)
	elapsed := m.Current().Elapsed
	if err := m.SetMode(ctx, id, meeting.ModeMeeting); err != nil {
		t.Fatal(err)
	}
	clk.Advance(time.Second)
	if m.Current().Elapsed < elapsed {
		t.Fatalf("timeline reset: %v before %v", m.Current().Elapsed, elapsed)
	}
	if err := m.Finish(ctx, id); err != nil {
		t.Fatal(err)
	}
}

func TestRecoverFixesWAV(t *testing.T) {
	ctx := context.Background()
	dir := t.TempDir()
	s, err := sqlitestore.Open(ctx, filepath.Join(dir, "db"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { s.Close() })
	audioDir := filepath.Join(dir, "meetings", "m1")
	if err := os.MkdirAll(audioDir, 0o755); err != nil {
		t.Fatal(err)
	}
	wav := filepath.Join(audioDir, "mic.wav")
	if err := os.WriteFile(wav, make([]byte, 44), 0o644); err != nil {
		t.Fatal(err)
	}
	_, err = s.Meetings().CreateMeeting(ctx, store.Meeting{
		ID: "m1", CreatedAt: time.Now(), Status: store.MeetingRecording,
		Mode: store.MeetingModeMeeting, Audio: "m1",
	})
	if err != nil {
		t.Fatal(err)
	}
	m := meeting.NewManager(meeting.Config{
		Store: s.Meetings(),
		Dir:   filepath.Join(dir, "meetings"),
	})
	got, err := m.Recover(ctx)
	if err != nil || len(got) != 1 {
		t.Fatalf("Recover: %v %d", err, len(got))
	}
	if got[0].Status != store.MeetingInterrupted {
		t.Fatalf("status %s", got[0].Status)
	}
	info, _ := os.Stat(wav)
	if info.Size() < 44 {
		t.Fatal("wav header not fixed")
	}
}

func TestFinishKeepHistoryNoAsking(t *testing.T) {
	m, ctx, _, _ := testManager(t, []byte{1}, nil, false)
	id, err := m.Start(ctx, meeting.StartRequest{Mode: meeting.ModeRecording})
	if err != nil {
		t.Fatal(err)
	}
	if err := m.Finish(ctx, id); err != nil {
		t.Fatal(err)
	}
	if m.Current().State != meeting.StateIdle {
		t.Fatalf("state %s", m.Current().State)
	}
}

func TestSaveAfterAsking(t *testing.T) {
	ctx := context.Background()
	dir := t.TempDir()
	s, err := sqlitestore.Open(ctx, filepath.Join(dir, "db"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { s.Close() })
	mic := newFakeAudio([]byte{2})
	m := meeting.NewManager(meeting.Config{
		Mic:     mic,
		Store:   s.Meetings(),
		Dir:     filepath.Join(dir, "meetings"),
		Privacy: func() settings.Privacy { return settings.Privacy{KeepHistory: false} },
		FreeSpace: func(string) (int64, error) {
			return meeting.DiskMinStartBytes() + 1, nil
		},
	})
	id, err := m.Start(ctx, meeting.StartRequest{Mode: meeting.ModeRecording})
	if err != nil {
		t.Fatal(err)
	}
	if err := m.Finish(ctx, id); err != nil {
		t.Fatal(err)
	}
	var after []meeting.State
	defer m.Subscribe(func(s meeting.Snapshot) { after = append(after, s.State) })()
	if err := m.Save(ctx, id); err != nil {
		t.Fatal(err)
	}
	mt, _, err := s.Meetings().Meeting(ctx, id)
	if err != nil || mt.Status != store.MeetingDone {
		t.Fatalf("saved row: %v %#v", err, mt)
	}
	// Save says so: the app's overlay, still asking otherwise, goes.
	if len(after) == 0 || after[len(after)-1].Active() {
		t.Fatalf("after Save the meeting showed %v", after)
	}
}

func TestResumeUsesNewCaptureJob(t *testing.T) {
	ctx := context.Background()
	dir := t.TempDir()
	s, err := sqlitestore.Open(ctx, filepath.Join(dir, "db"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { s.Close() })
	clk := newFakeClock(time.Unix(1_700_000_100, 0))
	mic := newFakeAudio([]byte{3})
	var captions context.Context
	m := meeting.NewManager(meeting.Config{
		Mic:   mic,
		Store: s.Meetings(),
		Dir:   filepath.Join(dir, "meetings"),
		Now:   clk.Now,
		LLM: func(ctx context.Context, _ string) (meeting.SummaryChat, error) {
			captions = ctx
			return &promptChat{}, nil
		},
		Settings: func() settings.Meeting { return settings.Meeting{NoAutoSummary: true} },
		Privacy:  func() settings.Privacy { return settings.Privacy{KeepHistory: true} },
		FreeSpace: func(string) (int64, error) {
			return meeting.DiskMinStartBytes() + 1, nil
		},
	})
	id, err := m.Start(ctx, meeting.StartRequest{Mode: meeting.ModeRecording, CaptionTarget: "en"})
	if err != nil {
		t.Fatal(err)
	}
	if err := m.Pause(ctx, id); err != nil {
		t.Fatal(err)
	}
	clk.Advance(2 * time.Second)
	if err := m.Resume(ctx, id); err != nil {
		t.Fatal(err)
	}
	jobs := mic.jobIDs()
	if len(jobs) < 2 {
		t.Fatalf("want two jobs, got %v", jobs)
	}
	if jobs[0] == jobs[1] {
		t.Fatalf("resume should start a new job: %v", jobs)
	}
	if captions == nil || captions.Err() != nil {
		t.Fatal("resume lost the caption worker")
	}
	if err := m.Finish(ctx, id); err != nil {
		t.Fatal(err)
	}
	if captions.Err() == nil {
		t.Fatal("finish left the caption worker running after resume")
	}
}

type recordCtxAudio struct {
	*fakeAudio
	ctxMu sync.Mutex
	ctxs  []context.Context
}

func (a *recordCtxAudio) Record(ctx context.Context, id string, p proto.CaptureParams, fn func(session.AudioEvent)) (proto.CaptureResult, error) {
	a.ctxMu.Lock()
	a.ctxs = append(a.ctxs, ctx)
	a.ctxMu.Unlock()
	return a.fakeAudio.Record(ctx, id, p, fn)
}

func (a *recordCtxAudio) recordedContexts() []context.Context {
	a.ctxMu.Lock()
	defer a.ctxMu.Unlock()
	out := make([]context.Context, len(a.ctxs))
	copy(out, a.ctxs)
	return out
}

func TestResumeKeepsRunContext(t *testing.T) {
	cases := []struct {
		name    string
		mode    meeting.Mode
		resumes int
		end     func(*meeting.Manager, context.Context, string) error
	}{
		{
			name:    "finish",
			mode:    meeting.ModeMeeting,
			resumes: 1,
			end:     (*meeting.Manager).Finish,
		},
		{
			name:    "discard_after_repeated_resume",
			mode:    meeting.ModeRecording,
			resumes: 2,
			end:     (*meeting.Manager).Discard,
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			mic := &recordCtxAudio{fakeAudio: newFakeAudio([]byte{3})}
			m, ctx, clk, _ := testManagerMic(t, mic, []byte{4}, false)
			id, err := m.Start(ctx, meeting.StartRequest{Mode: tc.mode})
			if err != nil {
				t.Fatal(err)
			}
			for range tc.resumes {
				if err := m.Pause(ctx, id); err != nil {
					t.Fatal(err)
				}
				clk.Advance(time.Second)
				if err := m.Resume(ctx, id); err != nil {
					t.Fatal(err)
				}
			}
			ctxs := mic.recordedContexts()
			want := tc.resumes + 1
			if len(ctxs) != want {
				t.Fatalf("recorded %d contexts, want %d", len(ctxs), want)
			}
			startCtx := ctxs[0]
			for i, c := range ctxs {
				if c != startCtx {
					t.Errorf("resume %d replaced the meeting run context", i)
				}
				if c.Err() != nil {
					t.Errorf("context %d cancelled while meeting still active: %v", i, c.Err())
				}
			}
			if err := tc.end(m, ctx, id); err != nil {
				t.Fatal(err)
			}
			if startCtx.Err() == nil {
				t.Fatal("ending the meeting left the initial run context (and watchDisk) uncancelled")
			}
		})
	}
}

func TestDiskLowEndsMeeting(t *testing.T) {
	ctx := context.Background()
	dir := t.TempDir()
	s, err := sqlitestore.Open(ctx, filepath.Join(dir, "db"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { s.Close() })
	var free atomic.Int64
	free.Store(meeting.DiskMinStartBytes() + 1)
	m := meeting.NewManager(meeting.Config{
		Mic:   newFakeAudio(make([]byte, 32)),
		Store: s.Meetings(),
		Dir:   filepath.Join(dir, "meetings"),
		FreeSpace: func(string) (int64, error) {
			return free.Load(), nil
		},
	})
	id, err := m.Start(ctx, meeting.StartRequest{Mode: meeting.ModeRecording})
	if err != nil {
		t.Fatal(err)
	}
	free.Store(meeting.DiskMinRecordBytes() - 1)
	deadline := time.Now().Add(6 * time.Second)
	for m.Current().State.Active() && time.Now().Before(deadline) {
		time.Sleep(100 * time.Millisecond)
	}
	if m.Current().State.Active() {
		t.Fatalf("still active after low disk")
	}
	mt, _, err := s.Meetings().Meeting(ctx, id)
	if err != nil || mt.Status != store.MeetingInterrupted {
		t.Fatalf("row status: %v %#v", err, mt)
	}
}
