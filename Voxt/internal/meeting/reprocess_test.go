package meeting_test

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/llm"
	"github.com/sgl-project/sglang-omni/Voxt/internal/meeting"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store/sqlitestore"
)

// TestReprocessKeepsOtherRecordings: a finished meeting whose recording
// was deleted has none to transcribe again, and asking for it must leave
// the other meetings' recordings alone. With the default settings the
// first pass deletes the recording, so the second one named the folder of
// every meeting's recordings and removed it.
func TestReprocessKeepsOtherRecordings(t *testing.T) {
	ctx := context.Background()
	root := t.TempDir()
	db, err := sqlitestore.Open(ctx, filepath.Join(root, "db"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { db.Close() })
	dir := filepath.Join(root, "meetings")
	for _, id := range []string{"talk", "memo"} {
		if err := os.MkdirAll(filepath.Join(dir, id), 0o755); err != nil {
			t.Fatal(err)
		}
	}
	writeWAV(t, filepath.Join(dir, "talk"), "mic.wav", tonePCM(rateSamples(2*time.Second)))
	writeWAV(t, filepath.Join(dir, "talk"), "system.wav", tonePCM(rateSamples(time.Second)))
	memo := filepath.Join(dir, "memo", "mic.wav")
	writeWAV(t, filepath.Join(dir, "memo"), "mic.wav", tonePCM(rateSamples(time.Second)))
	meetings := db.Meetings()
	if _, err := meetings.CreateMeeting(ctx, store.Meeting{
		ID: "talk", CreatedAt: time.Now(), Status: store.MeetingInterrupted,
		Mode: store.MeetingModeMeeting, Audio: "talk", DurationMS: 2000,
	}); err != nil {
		t.Fatal(err)
	}
	// Recording mode keeps its recording whatever the settings say.
	if _, err := meetings.CreateMeeting(ctx, store.Meeting{
		ID: "memo", CreatedAt: time.Now(), Status: store.MeetingDone,
		Mode: store.MeetingModeRecording, Audio: "memo",
	}); err != nil {
		t.Fatal(err)
	}
	speech := &seqFileASR{texts: []string{"mine", "theirs"}}
	mgr := meeting.NewManager(meeting.Config{
		Store:    meetings,
		Dir:      dir,
		Settings: func() settings.Meeting { return settings.Defaults().Features.Meeting },
		Privacy:  func() settings.Privacy { return settings.Defaults().Privacy },
		ASR: func(context.Context, meeting.Source) (meeting.TrackASR, error) {
			return meeting.TrackASR{Caps: speech.Caps(), File: speech}, nil
		},
	})
	if err := mgr.Reprocess(ctx, "talk"); err != nil {
		t.Fatal(err)
	}
	done, before, err := meetings.Meeting(ctx, "talk")
	if err != nil || done.Status != store.MeetingDone || done.Audio != "" || len(before) == 0 {
		t.Fatalf("after the first pass: status %s, audio %q, %d segments, err %v", done.Status, done.Audio, len(before), err)
	}
	if err := mgr.Reprocess(ctx, "talk"); !errors.Is(err, meeting.ErrNoRecording) {
		t.Fatalf("transcribing again without a recording: %v, want ErrNoRecording", err)
	}
	if _, err := os.Stat(memo); err != nil {
		t.Fatalf("the other meeting's recording: %v", err)
	}
	again, after, err := meetings.Meeting(ctx, "talk")
	if err != nil || again.Status != store.MeetingDone || len(after) != len(before) {
		t.Fatalf("the meeting changed: status %s, %d segments (was %d), err %v", again.Status, len(after), len(before), err)
	}
	// Continue processing: an interrupted meeting whose recording was swept
	// ends Done on its live transcript, and deletes nothing either.
	if _, err := meetings.CreateMeeting(ctx, store.Meeting{
		ID: "swept", CreatedAt: time.Now(), Status: store.MeetingInterrupted, Mode: store.MeetingModeMeeting,
	}); err != nil {
		t.Fatal(err)
	}
	if err := mgr.Reprocess(ctx, "swept"); err != nil {
		t.Fatal(err)
	}
	if swept, _, err := meetings.Meeting(ctx, "swept"); err != nil || swept.Status != store.MeetingDone {
		t.Fatalf("the swept meeting: status %s, err %v", swept.Status, err)
	}
	if _, err := os.Stat(memo); err != nil {
		t.Fatalf("the other meeting's recording after Continue: %v", err)
	}
}

// heldChat answers a correction once the test lets it.
type heldChat struct{ asked, answer chan struct{} }

func (c heldChat) Chat(context.Context, llm.Request) (llm.Response, error) {
	close(c.asked)
	<-c.answer
	return llm.Response{Text: `[{"i": 0, "text": "Voxt is free"}]`}, nil
}

// duringASR runs during before it recognises a track.
type duringASR struct {
	asr.FileTranscriber
	during func()
}

func (d duringASR) Transcribe(ctx context.Context, req asr.FileRequest) (asr.Result, error) {
	d.during()
	return d.FileTranscriber.Transcribe(ctx, req)
}

// The language model can answer a correction while the meeting is transcribed
// again. Saving it then changed the lines the pass had read, which refused the
// whole new transcript and left the meeting interrupted.
func TestReprocessWhileCorrecting(t *testing.T) {
	ctx := context.Background()
	root := t.TempDir()
	db, err := sqlitestore.Open(ctx, filepath.Join(root, "db"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { db.Close() })
	if err := os.MkdirAll(filepath.Join(root, "memo"), 0o755); err != nil {
		t.Fatal(err)
	}
	writeWAV(t, filepath.Join(root, "memo"), "mic.wav", tonePCM(rateSamples(2*time.Second)))
	meetings := db.Meetings()
	memo, err := meetings.CreateMeeting(ctx, store.Meeting{
		ID: "memo", CreatedAt: time.Now(), Status: store.MeetingDone, Mode: store.MeetingModeRecording, Audio: "memo",
	})
	if err != nil {
		t.Fatal(err)
	}
	if err := meetings.AppendSegments(ctx, memo.Seq, []store.MeetingSegment{{Source: store.SegmentMic, Speaker: "me", EndMS: 900, Text: "Box is free", Final: true}}); err != nil {
		t.Fatal(err)
	}
	chat, corrected := heldChat{asked: make(chan struct{}), answer: make(chan struct{})}, make(chan error, 1)
	speech := duringASR{&seqFileASR{texts: []string{"heard again"}}, func() {
		close(chat.answer)
		select {
		case err := <-corrected: // saved in the middle of the pass
			corrected <- err
		case <-time.After(200 * time.Millisecond):
		}
	}}
	mgr := meeting.NewManager(meeting.Config{
		Store:    meetings,
		Dir:      root,
		Settings: func() settings.Meeting { return settings.Defaults().Features.Meeting },
		Privacy:  func() settings.Privacy { return settings.Defaults().Privacy },
		LLM:      func(context.Context, string) (meeting.SummaryChat, error) { return chat, nil },
		ASR: func(context.Context, meeting.Source) (meeting.TrackASR, error) {
			return meeting.TrackASR{Caps: speech.Caps(), File: speech}, nil
		},
	})
	go func() { corrected <- mgr.CorrectTranscript(ctx, "memo") }()
	<-chat.asked
	if err := mgr.Reprocess(ctx, "memo"); err != nil {
		t.Errorf("transcribing again: %v", err)
	}
	if err := <-corrected; err != nil {
		t.Errorf("correcting: %v", err)
	}
	mt, segs, err := meetings.Meeting(ctx, "memo")
	if err != nil {
		t.Fatal(err)
	}
	var texts []string
	for _, s := range segs {
		texts = append(texts, s.Text)
	}
	if got := strings.Join(texts, "|"); mt.Status != store.MeetingDone || got != "heard again" {
		t.Errorf("status %s, lines %q, want done with the new transcript", mt.Status, got)
	}
}
