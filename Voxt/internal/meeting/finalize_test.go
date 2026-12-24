package meeting_test

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/meeting"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store/sqlitestore"
	"github.com/sgl-project/sglang-omni/Voxt/internal/vad"
)

func rateSamples(d time.Duration) int {
	return int(d.Seconds() * float64(asr.SampleRate))
}

type seqFileASR struct {
	texts  []string
	n      int
	failAt int
}

func (s *seqFileASR) Caps() asr.Caps { return asr.Caps{File: true} }

func (s *seqFileASR) Transcribe(context.Context, asr.FileRequest) (asr.Result, error) {
	s.n++
	if s.failAt > 0 && s.n == s.failAt {
		return asr.Result{}, errors.New("transcribe failed")
	}
	text := ""
	if s.n-1 < len(s.texts) {
		text = s.texts[s.n-1]
	}
	return asr.Result{Text: text}, nil
}

// watchedFileASR calls during before each request.
type watchedFileASR struct {
	*seqFileASR
	during func()
}

func (w watchedFileASR) Transcribe(ctx context.Context, req asr.FileRequest) (asr.Result, error) {
	w.during()
	return w.seqFileASR.Transcribe(ctx, req)
}

type fakeDiarizer struct {
	result   asr.Result
	requests []asr.FileRequest
}

func (f *fakeDiarizer) Caps() asr.Caps { return asr.Caps{File: true} }

func (f *fakeDiarizer) Diarize(_ context.Context, req asr.FileRequest) (asr.Result, error) {
	f.requests = append(f.requests, req)
	return f.result, nil
}

func writeWAV(t *testing.T, dir, name string, pcm []byte) {
	t.Helper()
	path := filepath.Join(dir, name)
	if err := os.WriteFile(path, asr.WAV(pcm, asr.SampleRate), 0o644); err != nil {
		t.Fatal(err)
	}
}

func TestFinalizeReplacesMicSegments(t *testing.T) {
	ctx := context.Background()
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
	pcm := tonePCM(rateSamples(2 * time.Second))
	writeWAV(t, meetDir, "mic.wav", pcm)
	writeWAV(t, meetDir, "system.wav", tonePCM(rateSamples(time.Second)))

	mt := store.Meeting{
		ID: "m1", CreatedAt: time.Now(), Status: store.MeetingDone,
		Mode: store.MeetingModeMeeting, Audio: "m1", DurationMS: 3000, VoiceInputs: "[[0,1900]]",
	}
	created, err := db.Meetings().CreateMeeting(ctx, mt)
	if err != nil {
		t.Fatal(err)
	}
	_ = db.Meetings().AppendSegments(ctx, created.Seq, []store.MeetingSegment{
		{Source: store.SegmentMic, Text: "live mic", StartMS: 0, EndMS: 500},
		{Source: store.SegmentSystem, Text: "live sys", StartMS: 0, EndMS: 500},
	})

	micASR := &seqFileASR{texts: []string{"final mic"}}
	sysASR := &seqFileASR{texts: []string{"final sys"}}
	cfg := meeting.Config{
		Store:    db.Meetings(),
		Dir:      filepath.Join(root, "meetings"),
		Settings: func() settings.Meeting { return settings.Meeting{} },
		Privacy:  func() settings.Privacy { return settings.Privacy{KeepHistory: true} },
		ASR: func(ctx context.Context, src meeting.Source) (meeting.TrackASR, error) {
			switch src {
			case meeting.SourceMic:
				return meeting.TrackASR{Caps: micASR.Caps(), File: micASR}, nil
			case meeting.SourceSystem:
				return meeting.TrackASR{Caps: sysASR.Caps(), File: sysASR}, nil
			default:
				return meeting.TrackASR{}, nil
			}
		},
	}

	if err := meeting.FinalizePass(ctx, cfg, created, nil); err != nil {
		t.Fatal(err)
	}
	_, segs, err := db.Meetings().Meeting(ctx, "m1")
	if err != nil {
		t.Fatal(err)
	}
	var micText, sysText string
	for _, s := range segs {
		switch s.Source {
		case store.SegmentMic:
			if s.Final {
				micText = s.Text
			}
		case store.SegmentSystem:
			if s.Final {
				sysText = s.Text
			}
		}
	}
	// The final chunk extends beyond the key release, but only by padding.
	for _, row := range segs {
		if row.Source == store.SegmentMic && (!row.Final || row.EndMS != 2000) {
			t.Fatalf("expected padded final chunk: %+v", row)
		}
	}
	chat := new(minutesRecorder)
	cfg.Settings = func() settings.Meeting { return settings.Meeting{ExcludeVoiceInputs: true} }
	cfg.LLM = func(context.Context, string) (meeting.SummaryChat, error) { return chat, nil }
	if err := meeting.NewManager(cfg).GenerateMeetingSummary(ctx, created.ID); err != nil {
		t.Fatal(err)
	}
	prompt := strings.Join(chat.prompts, " ")
	if strings.Contains(prompt, "final mic") || !strings.Contains(prompt, "final sys") {
		t.Fatalf("unexpected summary input: %s", prompt)
	}
	if micText != "final mic" || sysText != "final sys" {
		t.Fatalf("segments mic=%q sys=%q", micText, sysText)
	}
}

func TestFinalizeDiarizesSystemAndReloadsSpeakerLabels(t *testing.T) {
	ctx := context.Background()
	root := t.TempDir()
	db, err := sqlitestore.Open(ctx, filepath.Join(root, "db"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { db.Close() })
	meetDir := filepath.Join(root, "meetings", "m-speakers")
	if err := os.MkdirAll(meetDir, 0o755); err != nil {
		t.Fatal(err)
	}
	writeWAV(t, meetDir, "mic.wav", tonePCM(rateSamples(2*time.Second)))
	writeWAV(t, meetDir, "system.wav", tonePCM(rateSamples(5*time.Second)))
	mt, err := db.Meetings().CreateMeeting(ctx, store.Meeting{
		ID: "m-speakers", CreatedAt: time.Now(), Status: store.MeetingDone,
		Mode: store.MeetingModeMeeting, Audio: "m-speakers", DurationMS: 5000,
	})
	if err != nil {
		t.Fatal(err)
	}
	micASR := &seqFileASR{texts: []string{"final mic"}}
	sysASR := &seqFileASR{texts: []string{"plain system"}}
	wantHints := []string{"SGLang", "Voxt"}
	diarizer := &fakeDiarizer{result: asr.Result{Segments: []asr.SpeakerSegment{
		{Start: 500 * time.Millisecond, End: 1500 * time.Millisecond, Speaker: "S01", Text: "first"},
		{Start: 1500 * time.Millisecond, End: 2500 * time.Millisecond, Speaker: "S02", Text: "second"},
		{Start: 2500 * time.Millisecond, End: 3500 * time.Millisecond, Speaker: "S04", Text: "fourth"},
	}}}
	hold := &fakeModelHold{}
	cfg := meeting.Config{
		Store:     db.Meetings(),
		Dir:       filepath.Join(root, "meetings"),
		Settings:  func() settings.Meeting { return settings.Meeting{} },
		Privacy:   func() settings.Privacy { return settings.Privacy{KeepHistory: true} },
		ModelHold: hold,
		ASR: func(ctx context.Context, src meeting.Source) (meeting.TrackASR, error) {
			if src == meeting.SourceMic {
				return meeting.TrackASR{Caps: micASR.Caps(), File: micASR}, nil
			}
			return meeting.TrackASR{Caps: sysASR.Caps(), File: sysASR, Hints: wantHints}, nil
		},
		Diarizer: func(context.Context) (asr.Diarizer, error) {
			if hold.holds != 0 {
				t.Error("MTD resolved while the selected speech model was still held")
			}
			return diarizer, nil
		},
	}
	if err := meeting.FinalizePass(ctx, cfg, mt, nil); err != nil {
		t.Fatal(err)
	}
	if len(diarizer.requests) != 1 || len(diarizer.requests[0].Audio) != rateSamples(5*time.Second)*2 {
		t.Fatalf("diarizer requests %+v", diarizer.requests)
	}
	if !slices.Equal(diarizer.requests[0].Hints, wantHints) {
		t.Errorf("diarizer hot words = %q, want %q", diarizer.requests[0].Hints, wantHints)
	}
	if sysASR.n != 0 {
		t.Fatal("the plain system transcriber ran instead of MTD")
	}
	if err := db.Close(); err != nil {
		t.Fatal(err)
	}
	db, err = sqlitestore.Open(ctx, filepath.Join(root, "db"))
	if err != nil {
		t.Fatal(err)
	}
	_, segs, err := db.Meetings().Meeting(ctx, "m-speakers")
	if err != nil {
		t.Fatal(err)
	}
	var mic int
	var exports []meeting.ExportSegment
	for _, seg := range segs {
		if seg.Source == store.SegmentMic {
			mic++
			if seg.Speaker != "me" || seg.Text != "final mic" {
				t.Errorf("mic segment %+v", seg)
			}
			continue
		}
		exports = append(exports, meeting.ExportSegment{Start: time.Duration(seg.StartMS) * time.Millisecond, Speaker: seg.Speaker, Text: seg.Text})
	}
	if mic != 1 || len(exports) != 3 {
		t.Fatalf("segments %+v", segs)
	}
	for i, want := range []struct {
		speaker, text string
		startMS       int64
	}{{"s1", "first", 500}, {"s2", "second", 1500}, {"s4", "fourth", 2500}} {
		if exports[i].Speaker != want.speaker || exports[i].Text != want.text || exports[i].Start.Milliseconds() != want.startMS {
			t.Errorf("system %d: %+v", i, exports[i])
		}
	}
	transcript := meeting.ExportTxt(exports, nil)
	for _, want := range []string{"Speaker 1", "Speaker 2", "Speaker 4"} {
		if !strings.Contains(transcript, want) {
			t.Errorf("reloaded transcript %q lacks %q", transcript, want)
		}
	}
}

func TestFinalizeWithoutMTDUsesPlainSystemTrack(t *testing.T) {
	ctx := context.Background()
	root := t.TempDir()
	db, err := sqlitestore.Open(ctx, filepath.Join(root, "db"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { db.Close() })
	meetDir := filepath.Join(root, "meetings", "m-plain")
	if err := os.MkdirAll(meetDir, 0o755); err != nil {
		t.Fatal(err)
	}
	writeWAV(t, meetDir, "system.wav", tonePCM(rateSamples(time.Second)))
	mt, err := db.Meetings().CreateMeeting(ctx, store.Meeting{
		ID: "m-plain", CreatedAt: time.Now(), Status: store.MeetingDone,
		Mode: store.MeetingModeMeeting, Audio: "m-plain", DurationMS: 1000,
	})
	if err != nil {
		t.Fatal(err)
	}
	sysASR := &seqFileASR{texts: []string{"plain system"}}
	diarizer := &fakeDiarizer{}
	cfg := meeting.Config{
		Store:    db.Meetings(),
		Dir:      filepath.Join(root, "meetings"),
		Settings: func() settings.Meeting { return settings.Meeting{} },
		Privacy:  func() settings.Privacy { return settings.Privacy{KeepHistory: true} },
		ASR: func(context.Context, meeting.Source) (meeting.TrackASR, error) {
			return meeting.TrackASR{Caps: sysASR.Caps(), File: sysASR}, nil
		},
		Diarizer: func(context.Context) (asr.Diarizer, error) { return nil, nil },
	}
	if err := meeting.FinalizePass(ctx, cfg, mt, nil); err != nil {
		t.Fatal(err)
	}
	_, segs, err := db.Meetings().Meeting(ctx, "m-plain")
	if err != nil {
		t.Fatal(err)
	}
	if sysASR.n != 1 || len(diarizer.requests) != 0 || len(segs) != 1 || segs[0].Text != "plain system" || segs[0].Speaker != "" {
		t.Fatalf("segments %+v, plain calls %d, diarizer calls %d", segs, sysASR.n, len(diarizer.requests))
	}
}

func TestManagerFinalizeReleasesRecordingHoldBeforeMTD(t *testing.T) {
	ctx := context.Background()
	root := t.TempDir()
	db, err := sqlitestore.Open(ctx, filepath.Join(root, "db"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { db.Close() })
	pcm := tonePCM(rateSamples(time.Second))
	micASR := &seqFileASR{texts: []string{"mic"}}
	sysASR := &seqFileASR{texts: []string{"plain"}}
	hold := &fakeModelHold{}
	called := make(chan struct{})
	cfg := meeting.Config{
		Mic:       newFakeAudio(pcm),
		System:    newFakeAudio(pcm),
		Store:     db.Meetings(),
		Dir:       filepath.Join(root, "meetings"),
		Settings:  func() settings.Meeting { return settings.Meeting{NoAutoSummary: true} },
		Privacy:   func() settings.Privacy { return settings.Privacy{KeepHistory: true} },
		ModelHold: hold,
		ASR: func(_ context.Context, src meeting.Source) (meeting.TrackASR, error) {
			if src == meeting.SourceMic {
				return meeting.TrackASR{Caps: micASR.Caps(), File: micASR}, nil
			}
			return meeting.TrackASR{Caps: sysASR.Caps(), File: sysASR}, nil
		},
		Diarizer: func(context.Context) (asr.Diarizer, error) {
			defer close(called)
			if hold.holds != 0 {
				t.Errorf("MTD runs with %d selected-model holds", hold.holds)
			}
			return &fakeDiarizer{result: asr.Result{Segments: []asr.SpeakerSegment{{End: time.Second, Speaker: "S01", Text: "other"}}}}, nil
		},
	}
	mgr := meeting.NewManager(cfg)
	id, err := mgr.Start(ctx, meeting.StartRequest{Mode: meeting.ModeMeeting})
	if err != nil {
		t.Fatal(err)
	}
	if hold.holds != 1 {
		t.Fatalf("after Start: %d holds", hold.holds)
	}
	if err := mgr.Finish(ctx, id); err != nil {
		t.Fatal(err)
	}
	// It ended at once with nothing heard: it asks, and the user keeps it.
	if err := mgr.Save(ctx, id); err != nil {
		t.Fatal(err)
	}
	select {
	case <-called:
	case <-time.After(10 * time.Second):
		t.Fatal("MTD did not run")
	}
	for deadline := time.Now().Add(10 * time.Second); ; time.Sleep(5 * time.Millisecond) {
		mt, _, err := db.Meetings().Meeting(ctx, id)
		if err == nil && mt.Status == store.MeetingDone {
			break
		}
		if time.Now().After(deadline) {
			t.Fatalf("meeting %+v, err %v", mt, err)
		}
	}
	if hold.holds != 0 {
		t.Fatalf("after Finish: %d holds", hold.holds)
	}
	if micASR.n == 0 {
		t.Fatal("the selected model did not transcribe the microphone")
	}
}

func TestFinalizeFailureKeepsLiveAndRetry(t *testing.T) {
	ctx := context.Background()
	root := t.TempDir()
	db, err := sqlitestore.Open(ctx, filepath.Join(root, "db"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { db.Close() })
	meetDir := filepath.Join(root, "meetings", "m2")
	if err := os.MkdirAll(meetDir, 0o755); err != nil {
		t.Fatal(err)
	}
	long := tonePCM(rateSamples(70 * time.Second)) // two requests per track
	writeWAV(t, meetDir, "mic.wav", long)
	mt, _ := db.Meetings().CreateMeeting(ctx, store.Meeting{
		ID: "m2", CreatedAt: time.Now(), Status: store.MeetingInterrupted,
		Mode: store.MeetingModeMeeting, Audio: "m2",
	})
	_ = db.Meetings().AppendSegments(ctx, mt.Seq, []store.MeetingSegment{
		{Source: store.SegmentMic, Text: "live", StartMS: 0, EndMS: 1000},
	})

	micASR := &seqFileASR{texts: []string{"one", "two"}, failAt: 2}
	cfg := meeting.Config{
		Store:    db.Meetings(),
		Dir:      filepath.Join(root, "meetings"),
		Settings: func() settings.Meeting { return settings.Meeting{} },
		Privacy:  func() settings.Privacy { return settings.Privacy{} },
		ASR: func(ctx context.Context, src meeting.Source) (meeting.TrackASR, error) {
			return meeting.TrackASR{Caps: micASR.Caps(), File: micASR}, nil
		},
	}
	if err := meeting.FinalizePass(ctx, cfg, mt, nil); err == nil {
		t.Fatal("expected failure")
	}
	updated, segs, _ := db.Meetings().Meeting(ctx, "m2")
	if updated.Status != store.MeetingInterrupted {
		t.Fatalf("status %s", updated.Status)
	}
	if updated.AudioUntil.IsZero() {
		t.Fatal("expected audio_until on failure when KeepAudio is off")
	}
	for _, s := range segs {
		if s.Text == "live" && !s.Final {
			return
		}
	}
	t.Fatal("live segment missing")
}

func TestReprocessInterruptedMeeting(t *testing.T) {
	ctx := context.Background()
	root := t.TempDir()
	db, err := sqlitestore.Open(ctx, filepath.Join(root, "db"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { db.Close() })
	meetDir := filepath.Join(root, "meetings", "m3")
	if err := os.MkdirAll(meetDir, 0o755); err != nil {
		t.Fatal(err)
	}
	pcm := tonePCM(rateSamples(2 * time.Second))
	writeWAV(t, meetDir, "mic.wav", pcm)
	writeWAV(t, meetDir, "system.wav", tonePCM(rateSamples(time.Second)))
	mt, err := db.Meetings().CreateMeeting(ctx, store.Meeting{
		ID: "m3", CreatedAt: time.Now(), Status: store.MeetingInterrupted,
		Mode: store.MeetingModeMeeting, Audio: "m3", DurationMS: 2000,
	})
	if err != nil {
		t.Fatal(err)
	}
	_ = db.Meetings().AppendSegments(ctx, mt.Seq, []store.MeetingSegment{
		{Source: store.SegmentMic, Text: "live", StartMS: 0, EndMS: 500},
	})
	var mgr *meeting.Manager
	var during bool // the pass is reported while the recogniser works
	micASR := watchedFileASR{&seqFileASR{texts: []string{"final"}}, func() { _, _, during = mgr.Finishing("m3") }}
	sysASR := &seqFileASR{texts: []string{"sys final"}}
	cfg := meeting.Config{
		Store:    db.Meetings(),
		Dir:      filepath.Join(root, "meetings"),
		Settings: func() settings.Meeting { return settings.Meeting{} },
		Privacy:  func() settings.Privacy { return settings.Privacy{KeepHistory: true} },
		ASR: func(ctx context.Context, src meeting.Source) (meeting.TrackASR, error) {
			switch src {
			case meeting.SourceMic:
				return meeting.TrackASR{Caps: micASR.Caps(), File: micASR}, nil
			case meeting.SourceSystem:
				return meeting.TrackASR{Caps: sysASR.Caps(), File: sysASR}, nil
			default:
				return meeting.TrackASR{}, nil
			}
		},
	}
	mgr = meeting.NewManager(cfg)
	redraws := 0
	mgr.Subscribe(func(meeting.Snapshot) { redraws++ })
	if err := mgr.Reprocess(ctx, "m3"); err != nil {
		t.Fatal(err)
	}
	// An earlier meeting (not the manager's current one) shows its pass too.
	if _, progress, after := mgr.Finishing("m3"); !during || after || redraws < 2 {
		t.Fatalf("pass reported during %v, after %v (progress %v), %d redraws", during, after, progress, redraws)
	}
	updated, _, err := db.Meetings().Meeting(ctx, "m3")
	if err != nil || updated.Status != store.MeetingDone {
		t.Fatalf("status %s err %v", updated.Status, err)
	}
}

func TestFinalizeRecordingModeKeepsAudio(t *testing.T) {
	ctx := context.Background()
	root := t.TempDir()
	db, err := sqlitestore.Open(ctx, filepath.Join(root, "db"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { db.Close() })
	meetDir := filepath.Join(root, "meetings", "m4rec")
	if err := os.MkdirAll(meetDir, 0o755); err != nil {
		t.Fatal(err)
	}
	writeWAV(t, meetDir, "mic.wav", tonePCM(rateSamples(time.Second)))
	mt, _ := db.Meetings().CreateMeeting(ctx, store.Meeting{
		ID: "m4rec", CreatedAt: time.Now(), Status: store.MeetingDone,
		Mode: store.MeetingModeRecording, Audio: "m4rec",
	})
	micASR := &seqFileASR{texts: []string{"ok"}}
	cfg := meeting.Config{
		Store:    db.Meetings(),
		Dir:      filepath.Join(root, "meetings"),
		Settings: func() settings.Meeting { return settings.Meeting{} },
		Privacy:  func() settings.Privacy { return settings.Privacy{KeepHistory: true} },
		ASR: func(context.Context, meeting.Source) (meeting.TrackASR, error) {
			return meeting.TrackASR{Caps: micASR.Caps(), File: micASR}, nil
		},
	}
	if err := meeting.FinalizePass(ctx, cfg, mt, nil); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(meetDir); err != nil {
		t.Fatal("recording mode should keep audio folder")
	}
}

func TestFinalizeDeletesAudioWithoutKeep(t *testing.T) {
	ctx := context.Background()
	root := t.TempDir()
	db, err := sqlitestore.Open(ctx, filepath.Join(root, "db"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { db.Close() })
	meetDir := filepath.Join(root, "meetings", "m4")
	if err := os.MkdirAll(meetDir, 0o755); err != nil {
		t.Fatal(err)
	}
	writeWAV(t, meetDir, "mic.wav", tonePCM(rateSamples(time.Second)))
	mt, _ := db.Meetings().CreateMeeting(ctx, store.Meeting{
		ID: "m4", CreatedAt: time.Now(), Status: store.MeetingDone,
		Mode: store.MeetingModeMeeting, Audio: "m4",
	})
	micASR := &seqFileASR{texts: []string{"ok"}}
	cfg := meeting.Config{
		Store:    db.Meetings(),
		Dir:      filepath.Join(root, "meetings"),
		Settings: func() settings.Meeting { return settings.Meeting{} },
		Privacy:  func() settings.Privacy { return settings.Privacy{KeepHistory: true} },
		ASR: func(context.Context, meeting.Source) (meeting.TrackASR, error) {
			return meeting.TrackASR{Caps: micASR.Caps(), File: micASR}, nil
		},
		Compress: func(context.Context, string, string) error {
			t.Error("compressed a recording that is not kept")
			return nil
		},
	}
	if err := meeting.FinalizePass(ctx, cfg, mt, nil); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(meetDir); !os.IsNotExist(err) {
		t.Fatal("audio folder should be removed")
	}
	updated, _, _ := db.Meetings().Meeting(ctx, "m4")
	if updated.Audio != "" {
		t.Fatalf("audio ref %q", updated.Audio)
	}
}

func tonePCM(samples int) []byte {
	out := make([]byte, samples*2)
	for i := 0; i < samples; i++ {
		out[i*2] = 0x10
		out[i*2+1] = 0x7f
	}
	return out
}

// #3982: the final pass drops mic segments that are the system speech
// heard from the speakers, and keeps the user's own words.
func TestFinalizeDropsMicEcho(t *testing.T) {
	ctx := context.Background()
	root := t.TempDir()
	db, err := sqlitestore.Open(ctx, filepath.Join(root, "db"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { db.Close() })
	meetDir := filepath.Join(root, "meetings", "m3")
	if err := os.MkdirAll(meetDir, 0o755); err != nil {
		t.Fatal(err)
	}
	long := tonePCM(rateSamples(70 * time.Second)) // two chunks per track
	writeWAV(t, meetDir, "mic.wav", long)
	writeWAV(t, meetDir, "system.wav", long)
	mt, _ := db.Meetings().CreateMeeting(ctx, store.Meeting{
		ID: "m3", CreatedAt: time.Now(), Status: store.MeetingDone,
		Mode: store.MeetingModeMeeting, Audio: "m3",
	})
	echo := "然后一下出来，就是那整整齐齐的这个感觉。"
	own := "我自己不是做app这个背景的，所以觉得有点抽象。"
	micASR := &seqFileASR{texts: []string{"然后一下出来，就是那整整齐的这个感觉。", own}}
	sysASR := &seqFileASR{texts: []string{echo, "嗯。"}}
	cfg := meeting.Config{
		Store:    db.Meetings(),
		Dir:      filepath.Join(root, "meetings"),
		Settings: func() settings.Meeting { return settings.Meeting{} },
		Privacy:  func() settings.Privacy { return settings.Privacy{KeepHistory: true} },
		ASR: func(ctx context.Context, src meeting.Source) (meeting.TrackASR, error) {
			if src == meeting.SourceMic {
				return meeting.TrackASR{Caps: micASR.Caps(), File: micASR}, nil
			}
			return meeting.TrackASR{Caps: sysASR.Caps(), File: sysASR}, nil
		},
	}
	if err := meeting.FinalizePass(ctx, cfg, mt, nil); err != nil {
		t.Fatal(err)
	}
	_, segs, err := db.Meetings().Meeting(ctx, "m3")
	if err != nil {
		t.Fatal(err)
	}
	var mic, sys []string
	for _, s := range segs {
		if s.Source == store.SegmentMic {
			mic = append(mic, s.Text)
		} else {
			sys = append(sys, s.Text)
		}
	}
	if len(mic) != 1 || mic[0] != own {
		t.Fatalf("mic segments %q, want only %q", mic, own)
	}
	if len(sys) != 2 || sys[0] != echo {
		t.Fatalf("system segments %q", sys)
	}
}

type emptySpeechModel struct{ calls int }

func (m *emptySpeechModel) Speech(context.Context, []byte, int) ([]vad.Segment, error) {
	m.calls++
	return nil, nil
}
func (m *emptySpeechModel) Open(context.Context) (vad.ModelStream, error) { return nil, nil }

// #4683: when Silero succeeds with zero speech regions on a noisy track, the
// final pass trusts it instead of falling back to energy VAD and sending the
// noise to ASR.
func TestFinalizeTrustsEmptySileroOnNoiseTrack(t *testing.T) {
	ctx := context.Background()
	root := t.TempDir()
	db, err := sqlitestore.Open(ctx, filepath.Join(root, "db"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { db.Close() })
	meetDir := filepath.Join(root, "meetings", "m-noise")
	if err := os.MkdirAll(meetDir, 0o755); err != nil {
		t.Fatal(err)
	}
	// Loud audio that energy VAD would classify as speech, but Silero rejects.
	writeWAV(t, meetDir, "mic.wav", tonePCM(rateSamples(5*time.Second)))
	mt, err := db.Meetings().CreateMeeting(ctx, store.Meeting{
		ID: "m-noise", CreatedAt: time.Now(), Status: store.MeetingDone,
		Mode: store.MeetingModeRecording, Audio: "m-noise", DurationMS: 5000,
	})
	if err != nil {
		t.Fatal(err)
	}
	_ = db.Meetings().AppendSegments(ctx, mt.Seq, []store.MeetingSegment{
		{Source: store.SegmentMic, Text: "fabricated live gibberish", StartMS: 0, EndMS: 5000},
	})
	micASR := &seqFileASR{texts: []string{"Subtitles by the Amara.org community"}}
	silero := &emptySpeechModel{}
	cfg := meeting.Config{
		Store:    db.Meetings(),
		Dir:      filepath.Join(root, "meetings"),
		Settings: func() settings.Meeting { return settings.Meeting{} },
		Privacy:  func() settings.Privacy { return settings.Privacy{KeepHistory: true} },
		VAD:      silero,
		ASR: func(context.Context, meeting.Source) (meeting.TrackASR, error) {
			return meeting.TrackASR{Caps: micASR.Caps(), File: micASR}, nil
		},
	}
	if err := meeting.FinalizePass(ctx, cfg, mt, nil); err != nil {
		t.Fatal(err)
	}
	if silero.calls != 1 || micASR.n != 0 {
		t.Fatalf("silero calls=%d asr calls=%d, want 1 and 0", silero.calls, micASR.n)
	}
	_, segs, err := db.Meetings().Meeting(ctx, "m-noise")
	if err != nil {
		t.Fatal(err)
	}
	if len(segs) != 0 {
		t.Fatalf("noise track kept segments %+v, want empty", segs)
	}
}

// TestFinalizeCutsAsDictation: a track's final pass is cut into the
// model's pieces (TrackASR.Pieces), as dictation cuts a recording: 100 s
// of a steady tone, with no pause and no quieter moment, is cut at the
// first quietest window past Min (10 s) until the rest fits in Max (25 s),
// 9 requests; the meeting's own 60 s chunks make 2.
func TestFinalizeCutsAsDictation(t *testing.T) {
	for _, c := range []struct {
		pieces asr.Pieces
		want   int
	}{{asr.Pieces{}, 2}, {asr.Pieces{Min: 10 * time.Second, Max: 25 * time.Second, PauseMin: 300 * time.Millisecond}, 9}} {
		ctx := context.Background()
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
		writeWAV(t, meetDir, "mic.wav", tonePCM(rateSamples(100*time.Second)))
		created, err := db.Meetings().CreateMeeting(ctx, store.Meeting{ID: "m1", CreatedAt: time.Now(), Status: store.MeetingDone,
			Mode: store.MeetingModeRecording, Audio: "m1", DurationMS: 100000})
		if err != nil {
			t.Fatal(err)
		}
		file := &seqFileASR{texts: []string{"a", "b", "c", "d", "e", "f"}}
		cfg := meeting.Config{
			Store:    db.Meetings(),
			Dir:      filepath.Join(root, "meetings"),
			Settings: func() settings.Meeting { return settings.Meeting{} },
			Privacy:  func() settings.Privacy { return settings.Privacy{KeepHistory: true} },
			ASR: func(context.Context, meeting.Source) (meeting.TrackASR, error) {
				return meeting.TrackASR{Caps: file.Caps(), File: file, Pieces: c.pieces}, nil
			},
		}
		if err := meeting.FinalizePass(ctx, cfg, created, nil); err != nil {
			t.Fatal(err)
		}
		if file.n != c.want {
			t.Errorf("pieces %+v: %d requests, want %d", c.pieces, file.n, c.want)
		}
	}
}
