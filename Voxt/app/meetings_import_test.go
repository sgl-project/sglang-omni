package main

import (
	"context"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

func importTestApp(t *testing.T) (*app, *ui.Tester, func()) {
	t.Helper()
	a, _, tt := newTestApp(t)
	a.local = &meetingMTDLocal{provider: &transcribeDiarizerFake{}}
	a.prefs.General.MainLanguage = "en"
	a.prefs.Features.Meeting.Speakers = false
	a.prefs.Privacy.KeepHistory = true
	a.prefs.Features.Meeting.NoAutoSummary = true // domain tests cover the summary prompt
	a.updateSettings(func(s *settings.Settings) {
		s.General.MainLanguage = "en"
		s.Features.Meeting.Speakers = false
		s.Features.Meeting.NoAutoSummary = true
	})
	oldChoose, oldDecode := chooseRecordingFile, decodeRecording
	t.Cleanup(func() {
		chooseRecordingFile, decodeRecording = oldChoose, oldDecode
	})
	chooseRecordingFile = func(_ *app, then func(string)) { then("Weekly sync.m4a") }
	decodeRecording = func(_ context.Context, _, wavPath string) error {
		return os.WriteFile(wavPath, asr.WAV(tone(1), asr.SampleRate), 0o644)
	}
	a.navigate("/meetings")
	return a, tt, queuePosts(a)
}

func waitForImport(t *testing.T, tt *ui.Tester, drain func(), done func() bool) {
	t.Helper()
	waitFrames(t, tt, func() bool {
		drain()
		return done()
	})
}

func TestMeetingImportLabelsSpeakersAndOpensOrdinaryDetail(t *testing.T) {
	a, tt, drain := importTestApp(t)
	a.meetingImport()
	waitForImport(t, tt, drain, func() bool {
		return a.mvUI.importing == nil && a.mv.detail != nil && !a.mv.detail.loading && a.mv.detail.meeting.Status == store.MeetingDone
	})
	id := a.mv.detail.id
	stored, segments, err := a.lib.store.Meetings().Meeting(context.Background(), id)
	if err != nil {
		t.Fatal(err)
	}
	if stored.Mode != store.MeetingModeImport || len(segments) != 2 || segments[0].Speaker != "s1" || segments[1].Speaker != "s2" {
		t.Fatalf("ordinary imported meeting: %+v segments=%+v", stored, segments)
	}
	if len(a.mv.detailView.Voices) != 2 {
		t.Fatalf("the ordinary detail does not expose the imported voices: %+v", a.mv.detailView.Voices)
	}
	a.renameMeetingSpeakers(id, map[string]string{"s1": "Ada", "s2": "Grace"})
	waitForImport(t, tt, drain, func() bool {
		stored, _, err := a.lib.store.Meetings().Meeting(context.Background(), id)
		return err == nil && speakerNamesForImportTest(stored.Speakers)["s1"] == "Ada"
	})
	stored, _, _ = a.lib.store.Meetings().Meeting(context.Background(), id)
	names := speakerNamesForImportTest(stored.Speakers)
	if names["s1"] != "Ada" || names["s2"] != "Grace" {
		t.Fatalf("renaming imported speakers through the ordinary action: %+v", names)
	}
}

func speakerNamesForImportTest(raw string) map[string]string {
	out := map[string]string{}
	_ = json.Unmarshal([]byte(raw), &out)
	return out
}

func TestMeetingImportPrerequisites(t *testing.T) {
	t.Run("speaker model", func(t *testing.T) {
		a, tt, _ := importTestApp(t)
		a.local = &fakeLocal{ASRP: &fakeTranscriptions{}}
		chooseRecordingFile = func(*app, func(string)) { t.Fatal("the picker opened without MTD") }
		a.meetingImport()
		if !a.mvUI.importNoMTD {
			t.Fatal("missing MTD was not explained")
		}
		a.navigate("/meetings")
		frames(tt)
		if !has(tt, "MOSS-Transcribe-Diarize is not downloaded") {
			t.Fatalf("missing MTD dialog: %q", tt.Texts())
		}
	})
	t.Run("language", func(t *testing.T) {
		a, tt, _ := importTestApp(t)
		a.prefs.General.MainLanguage = "ko"
		a.updateSettings(func(s *settings.Settings) { s.General.MainLanguage = "ko" })
		chooseRecordingFile = func(*app, func(string)) { t.Fatal("the picker opened for an unsupported language") }
		a.meetingImport()
		if !a.mvUI.importNoLanguage {
			t.Fatal("unsupported recording language was not explained")
		}
		a.navigate("/meetings")
		frames(tt)
		if !has(tt, "Choose the recording's language") {
			t.Fatalf("language dialog: %q", tt.Texts())
		}
	})
	t.Run("history", func(t *testing.T) {
		a, tt, _ := importTestApp(t)
		a.prefs.Privacy.KeepHistory = false
		a.updateSettings(func(s *settings.Settings) { s.Privacy.KeepHistory = false })
		chooseRecordingFile = func(*app, func(string)) { t.Fatal("the picker opened with history off") }
		a.meetingImport()
		if !a.mvUI.importNoHistory {
			t.Fatal("history-off refusal was not explained")
		}
		a.navigate("/meetings")
		frames(tt)
		if !has(tt, "Keep a history is off") {
			t.Fatalf("history dialog: %q", tt.Texts())
		}
	})
}

func TestMeetingImportUnsupportedFileShowsErrorAndLeavesNoMeeting(t *testing.T) {
	a, _, drain := importTestApp(t)
	decodeRecording = func(context.Context, string, string) error {
		return errors.New("not an audio or video file macOS can read")
	}
	a.meetingImport()
	drain()
	if len(a.toasts) != 1 || !strings.Contains(a.toasts[0], "not an audio or video file") {
		t.Fatalf("unsupported file feedback: %q", a.toasts)
	}
	list, err := a.lib.store.Meetings().ListMeetings(context.Background(), store.MeetingQuery{})
	entries, readErr := os.ReadDir(filepath.Join(a.dataDir(), "meetings"))
	if err != nil || readErr != nil || len(list) != 0 || len(entries) != 0 {
		t.Fatalf("unsupported import left meetings=%d entries=%d errors=%v/%v", len(list), len(entries), err, readErr)
	}
}

func TestMeetingImportCancelLeavesResumableMeeting(t *testing.T) {
	a, tt, drain := importTestApp(t)
	decoding := make(chan struct{})
	go func() { // the Cancel button, while the test app runs actions inline
		<-decoding
		a.mvUI.importing.cancel()
	}()
	decodeRecording = func(ctx context.Context, _, wavPath string) error {
		if err := os.WriteFile(wavPath, asr.WAV(tone(1), asr.SampleRate), 0o644); err != nil {
			return err
		}
		frames(tt)
		if !has(tt, "Importing Weekly sync.m4a…") || !has(tt, "Cancel") {
			t.Errorf("import progress row: %q", tt.Texts())
		}
		close(decoding)
		<-ctx.Done()
		return ctx.Err()
	}
	a.meetingImport()
	drain()
	list, err := a.lib.store.Meetings().ListMeetings(context.Background(), store.MeetingQuery{})
	if err != nil || len(list) != 1 || list[0].Status != store.MeetingInterrupted {
		t.Fatalf("cancelled import: %+v err=%v", list, err)
	}
	wav := filepath.Join(a.dataDir(), "meetings", list[0].ID, "system.wav")
	if _, err := os.Stat(wav); err != nil {
		t.Fatalf("cancelled import left no readable WAV for Continue processing: %v", err)
	}
}

func TestDecodeRecordingUsesTheSamePCMAsTranscribe(t *testing.T) {
	dir := t.TempDir()
	in := filepath.Join(dir, "input.wav")
	if err := os.WriteFile(in, asr.WAV(tone(1), 48000), 0o644); err != nil {
		t.Fatal(err)
	}
	want, err := decodeAudio(in)
	if err != nil {
		t.Fatal(err)
	}
	out := filepath.Join(dir, "system.wav")
	if err := decodeRecording(context.Background(), in, out); err != nil {
		t.Fatal(err)
	}
	data, err := os.ReadFile(out)
	if err != nil {
		t.Fatal(err)
	}
	got, rate, channels, err := asr.ReadWAV(data)
	if err != nil || rate != asr.SampleRate || channels != 1 || len(got) != len(want) {
		t.Fatalf("decoded import pcm=%d rate=%d channels=%d err=%v; transcribe pcm=%d", len(got), rate, channels, err, len(want))
	}
	if err := decodeRecording(context.Background(), filepath.Join(dir, "missing.mp4"), filepath.Join(dir, "missing.wav")); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("missing input: %v", err)
	}
}
