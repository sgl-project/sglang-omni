package meeting

import (
	"context"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store/sqlitestore"
)

func TestSpeakerModelInstallRecoversCurrentMeeting(t *testing.T) {
	ctx := context.Background()
	db, err := sqlitestore.Open(ctx, filepath.Join(t.TempDir(), "db"))
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	row, err := db.Meetings().CreateMeeting(ctx, store.Meeting{ID: "voices", Mode: store.MeetingModeMeeting, Status: store.MeetingRecording})
	if err != nil {
		t.Fatal(err)
	}
	ready := make(chan struct{})
	close(ready)
	model := &voiceTestModel{ready: ready, entered: make(chan struct{}, 1)}
	now := time.Unix(1700000002, 0)
	var installed atomic.Bool
	m := NewManager(Config{
		Store: db.Meetings(), Now: func() time.Time { return now }, SpeakerModel: model,
		SpeakerReady: installed.Load,
		Settings:     func() settings.Meeting { return settings.Meeting{LiveSpeakers: true} },
		ASR:          func(context.Context, Source) (TrackASR, error) { return TrackASR{}, nil },
	})
	m.id, m.seq, m.mode, m.state = "voices", row.Seq, ModeMeeting, StateRecording
	m.snap = Snapshot{ID: "voices", Mode: ModeMeeting, State: StateRecording}
	m.timeline = newTimeline(m.cfg.Now, now)
	m.tracks[SourceSystem] = &track{src: SourceSystem}

	m.mu.Lock()
	m.speakerRunLocked()
	m.mu.Unlock()
	before := m.Current()
	if !before.SpeakerFailed || before.Problem == nil || before.Problem.Key != ProblemKeySpeakerStopped {
		t.Fatalf("missing model did not raise the live warning: %+v", before)
	}
	m.commitSegment(Segment{ID: "a", Source: SourceSystem, Start: 0, End: 4 * time.Second, Text: "First voice."}, nil)
	m.segWrites.Wait()
	m.commitSegment(Segment{ID: "b", Source: SourceSystem, Start: 10 * time.Second, End: 14 * time.Second, Text: "Second voice."}, nil)
	m.segWrites.Wait()
	if got := m.Current().Segments; len(got) != 2 || got[0].Speaker != "" || got[1].Speaker != "" {
		t.Fatalf("the missing model invented speaker labels or lost transcription: %+v", got)
	}
	unlabeled := ExportMarkdown("", SegmentsForExport(m.Current().Segments), nil)
	if !strings.Contains(unlabeled, "Them") || strings.Contains(unlabeled, "Speaker 1") {
		t.Fatalf("unlabeled minutes must stay honest: %q", unlabeled)
	}

	installed.Store(true)
	m.RefreshLiveSpeakers()
	m.mu.Lock()
	run := m.voice
	m.mu.Unlock()
	if run == nil {
		t.Fatal("installing the model did not reopen the speaker model")
	}
	defer run.close()
	<-model.entered
	run.offer(0, make([]byte, asr.BytesPerSecond*20))
	drainCtx, cancel := context.WithTimeout(ctx, 5*time.Second)
	defer cancel()
	if err := run.drain(drainCtx); err != nil {
		t.Fatal(err)
	}

	after := m.Current()
	if after.SpeakerFailed || after.Problem != nil {
		t.Fatalf("the warning stayed after installation: %+v", after)
	}
	if len(after.Segments) != 2 || after.Segments[0].Speaker != "s1" || after.Segments[1].Speaker != "s2" {
		t.Fatalf("later speaker labels did not recover: %+v", after.Segments)
	}
	if after.LiveSpeakers[SourceSystem] == "" {
		t.Fatal("live speaker labels did not resume")
	}
}
