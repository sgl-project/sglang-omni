package meeting_test

import (
	"bytes"
	"context"
	"errors"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/llm"
	"github.com/sgl-project/sglang-omni/Voxt/internal/meeting"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store/sqlitestore"
)

// fakeAAC stands in for afconvert and ExtAudioFile: a marked copy of the
// WAV, which only decode reads back.
type fakeAAC struct {
	encoded, decoded []string
	fail             error
	before           func() // runs as each encoding starts
}

const fakeAACMark = "fake-aac:"

func (f *fakeAAC) encode(_ context.Context, wav, out string) error {
	f.encoded = append(f.encoded, filepath.Base(wav))
	if f.before != nil {
		f.before()
	}
	data, err := os.ReadFile(wav)
	if err != nil {
		return err
	}
	if err := os.WriteFile(out, append([]byte(fakeAACMark), data...), 0o644); err != nil {
		return err
	}
	return f.fail
}

func (f *fakeAAC) decode(path string) ([]byte, int, error) {
	f.decoded = append(f.decoded, filepath.Base(path))
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, 0, err
	}
	wav, ok := bytes.CutPrefix(data, []byte(fakeAACMark))
	if !ok {
		return nil, 0, errors.New("not fake AAC")
	}
	pcm, rate, _, err := asr.ReadWAV(wav)
	return pcm, rate, err
}

func compressFixture(t *testing.T, id string, privacy settings.Privacy, sysPCM []byte, mic, sys *seqFileASR) (meeting.Config, store.Meetings, string) {
	t.Helper()
	ctx := context.Background()
	root := t.TempDir()
	db, err := sqlitestore.Open(ctx, filepath.Join(root, "db"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { db.Close() })
	dir := filepath.Join(root, "meetings", id)
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	writeWAV(t, dir, "mic.wav", tonePCM(rateSamples(2*time.Second)))
	writeWAV(t, dir, "system.wav", sysPCM)
	// As a pass that failed while recordings were not kept leaves it.
	if _, err := db.Meetings().CreateMeeting(ctx, store.Meeting{
		ID: id, CreatedAt: time.Now(), Status: store.MeetingInterrupted,
		Mode: store.MeetingModeMeeting, Audio: id, DurationMS: 2000,
		AudioUntil: time.Now().Add(7 * 24 * time.Hour),
	}); err != nil {
		t.Fatal(err)
	}
	cfg := meeting.Config{
		Store:    db.Meetings(),
		Dir:      filepath.Join(root, "meetings"),
		Settings: func() settings.Meeting { return settings.Meeting{} },
		Privacy:  func() settings.Privacy { return privacy },
		ASR: func(_ context.Context, src meeting.Source) (meeting.TrackASR, error) {
			if src == meeting.SourceSystem {
				return meeting.TrackASR{Caps: sys.Caps(), File: sys}, nil
			}
			return meeting.TrackASR{Caps: mic.Caps(), File: mic}, nil
		},
	}
	return cfg, db.Meetings(), dir
}

func names(t *testing.T, dir string) []string {
	t.Helper()
	entries, err := os.ReadDir(dir)
	if err != nil {
		t.Fatal(err)
	}
	var out []string
	for _, e := range entries {
		out = append(out, e.Name())
	}
	return out
}

func finalText(t *testing.T, db store.Meetings, id string, src store.SegmentSource) string {
	t.Helper()
	_, segs, err := db.Meeting(context.Background(), id)
	if err != nil {
		t.Fatal(err)
	}
	var texts []string
	for _, s := range segs {
		if s.Source == src && s.Final {
			texts = append(texts, s.Text)
		}
	}
	return strings.Join(texts, " ")
}

// A kept recording becomes .m4a once the meeting is done, after the final
// pass, which still reads the WAVs; playback and reprocessing read the .m4a.
func TestFinalizeCompressesKeptRecording(t *testing.T) {
	ctx := context.Background()
	mic := &seqFileASR{texts: []string{"first", "again"}}
	sys := &seqFileASR{texts: []string{"sys first", "sys again"}}
	cfg, db, dir := compressFixture(t, "m5", settings.Privacy{KeepHistory: true, KeepAudio: true}, tonePCM(rateSamples(time.Second)), mic, sys)
	aac := &fakeAAC{}
	aac.before = func() {
		if mt, _, err := db.Meeting(ctx, "m5"); err != nil || mt.Status != store.MeetingDone {
			t.Errorf("compressing while the meeting is %s (err %v); a slow afconvert would hold it", mt.Status, err)
		}
	}
	cfg.Compress, cfg.Decode = aac.encode, aac.decode
	mgr := meeting.NewManager(cfg)
	if err := mgr.Reprocess(ctx, "m5"); err != nil {
		t.Fatal(err)
	}
	meeting.WaitCompressForTest(mgr)
	if got := finalText(t, db, "m5", store.SegmentMic); got != "first" {
		t.Fatalf("mic final %q", got)
	}
	if mt, _, _ := db.Meeting(ctx, "m5"); !mt.AudioUntil.IsZero() {
		t.Fatalf("the kept recording still expires at %v", mt.AudioUntil)
	}
	if len(aac.decoded) != 0 {
		t.Fatalf("the first pass decoded %v; it reads the WAVs", aac.decoded)
	}
	if got := names(t, dir); !slices.Equal(got, []string{"mic.m4a", "system.m4a"}) {
		t.Fatalf("folder holds %v", got)
	}
	want := []string{filepath.Join(dir, "mic.m4a"), filepath.Join(dir, "system.m4a")}
	if got := meeting.TrackPaths(dir); !slices.Equal(got, want) {
		t.Fatalf("tracks %v", got)
	}
	if !meeting.AudioFolderReady(cfg.Dir, "m5") {
		t.Fatal("a compressed folder is not ready to play")
	}

	if err := mgr.Reprocess(ctx, "m5"); err != nil {
		t.Fatal(err)
	}
	meeting.WaitCompressForTest(mgr)
	if got := finalText(t, db, "m5", store.SegmentMic); got != "again" {
		t.Fatalf("mic final after reprocess %q", got)
	}
	if !slices.Contains(aac.decoded, "mic.m4a") || !slices.Contains(aac.decoded, "system.m4a") {
		t.Fatalf("reprocess decoded %v", aac.decoded)
	}
	if len(aac.encoded) != 2 {
		t.Fatalf("encoded %v; the .m4a files are kept as they are", aac.encoded)
	}
}

// A track that fails to compress keeps its WAV and leaves no part file. If
// an .m4a is already beside the WAV (a crash after the rename), the .m4a
// stays and the WAV is deleted.
func TestFinalizeKeepsWAVWhenCompressFails(t *testing.T) {
	ctx := context.Background()
	mic := &seqFileASR{texts: []string{"ok"}}
	sys := &seqFileASR{texts: []string{"sys ok"}}
	cfg, db, dir := compressFixture(t, "m6", settings.Privacy{KeepHistory: true, KeepAudio: true}, tonePCM(rateSamples(time.Second)), mic, sys)
	aac := &fakeAAC{fail: errors.New("afconvert: exit status 1")}
	cfg.Compress, cfg.Decode = aac.encode, aac.decode
	sysWAV, err := os.ReadFile(filepath.Join(dir, "system.wav"))
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "system.m4a"), append([]byte(fakeAACMark), sysWAV...), 0o644); err != nil {
		t.Fatal(err)
	}
	var warned []string
	cfg.Warn = func(msg string) { warned = append(warned, msg) }
	mgr := meeting.NewManager(cfg)
	if err := mgr.Reprocess(ctx, "m6"); err != nil {
		t.Fatal(err)
	}
	meeting.WaitCompressForTest(mgr)
	if got := names(t, dir); !slices.Equal(got, []string{"mic.wav", "system.m4a"}) {
		t.Fatalf("folder holds %v", got)
	}
	if !slices.Equal(aac.encoded, []string{"mic.wav"}) {
		t.Fatalf("encoded %v", aac.encoded)
	}
	if len(warned) != 1 || !strings.Contains(warned[0], "mic") || !strings.Contains(warned[0], "afconvert") {
		t.Fatalf("warned %q", warned)
	}
	updated, _, _ := db.Meeting(ctx, "m6")
	if updated.Status != store.MeetingDone || updated.Audio != "m6" {
		t.Fatalf("status %s audio %q", updated.Status, updated.Audio)
	}
}

// A track that recorded nothing (a WAV header alone) has nothing to keep:
// its WAV goes, without an .m4a.
func TestFinalizeDropsEmptyTrack(t *testing.T) {
	ctx := context.Background()
	mic := &seqFileASR{texts: []string{"ok"}}
	cfg, _, dir := compressFixture(t, "m7", settings.Privacy{KeepHistory: true, KeepAudio: true}, nil, mic, &seqFileASR{})
	aac := &fakeAAC{}
	cfg.Compress, cfg.Decode = aac.encode, aac.decode
	mgr := meeting.NewManager(cfg)
	if err := mgr.Reprocess(ctx, "m7"); err != nil {
		t.Fatal(err)
	}
	meeting.WaitCompressForTest(mgr)
	if got := names(t, dir); !slices.Equal(got, []string{"mic.m4a"}) {
		t.Fatalf("folder holds %v", got)
	}
	if !slices.Equal(aac.encoded, []string{"mic.wav"}) {
		t.Fatalf("encoded %v", aac.encoded)
	}
}

func TestFinishCompressesWithoutFinalPass(t *testing.T) {
	ctx := context.Background()
	root := t.TempDir()
	db, err := sqlitestore.Open(ctx, filepath.Join(root, "db"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { db.Close() })
	aac := &fakeAAC{}
	m := meeting.NewManager(meeting.Config{
		Mic:       newFakeAudio(tonePCM(rateSamples(time.Second))),
		Store:     db.Meetings(),
		Dir:       filepath.Join(root, "meetings"),
		Privacy:   func() settings.Privacy { return settings.Privacy{KeepHistory: true} },
		Settings:  func() settings.Meeting { return settings.Meeting{NoFinalPass: true, NoAutoSummary: true} },
		FreeSpace: func(string) (int64, error) { return meeting.DiskMinStartBytes() + 1, nil },
		Compress:  aac.encode,
	})
	id, err := m.Start(ctx, meeting.StartRequest{Mode: meeting.ModeRecording})
	if err != nil {
		t.Fatal(err)
	}
	if err := m.Finish(ctx, id); err != nil {
		t.Fatal(err)
	}
	meeting.WaitCompressForTest(m)
	if got := names(t, filepath.Join(root, "meetings", id)); !slices.Equal(got, []string{"mic.m4a"}) {
		t.Fatalf("folder %v, want the recording kept as M4A", got)
	}
}

// After the final pass, Done is shown before the recording is compressed,
// so a slow afconvert does not hold the meeting in Finishing; and the
// correction and summary that follow the pass do not stop it.
func TestFinishCompressesAfterDone(t *testing.T) {
	ctx := context.Background()
	root := t.TempDir()
	db, err := sqlitestore.Open(ctx, filepath.Join(root, "db"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { db.Close() })
	pcm := tonePCM(rateSamples(time.Second))
	micASR, sysASR := &seqFileASR{texts: []string{"mic"}}, &seqFileASR{texts: []string{"sys"}}
	var m *meeting.Manager
	aac := &fakeAAC{}
	summarized := make(chan struct{})
	var once sync.Once
	compress := func(ctx context.Context, wav, out string) error {
		if s := m.Current(); s.State == meeting.StateFinishing {
			t.Error("compressing while the meeting shows Finishing")
		}
		select {
		case <-summarized:
		case <-time.After(10 * time.Second):
			t.Error("no summary while compressing")
		}
		if ctx.Err() != nil {
			t.Errorf("the correction after the pass stopped afconvert: %v", ctx.Err())
		}
		return aac.encode(ctx, wav, out)
	}
	m = meeting.NewManager(meeting.Config{
		Mic:       newFakeAudio(pcm),
		System:    newFakeAudio(pcm),
		Store:     db.Meetings(),
		Dir:       filepath.Join(root, "meetings"),
		Settings:  func() settings.Meeting { return settings.Meeting{LLM: "remote"} },
		Privacy:   func() settings.Privacy { return settings.Privacy{KeepHistory: true, KeepAudio: true} },
		FreeSpace: func(string) (int64, error) { return meeting.DiskMinStartBytes() + 1, nil },
		Compress:  compress,
		LLM:       func(context.Context, string) (meeting.SummaryChat, error) { return emptyChat{}, nil },
		Updated:   func(string) { once.Do(func() { close(summarized) }) },
		ASR: func(_ context.Context, src meeting.Source) (meeting.TrackASR, error) {
			if src == meeting.SourceMic {
				return meeting.TrackASR{Caps: micASR.Caps(), File: micASR}, nil
			}
			return meeting.TrackASR{Caps: sysASR.Caps(), File: sysASR}, nil
		},
	})
	id, err := m.Start(ctx, meeting.StartRequest{Mode: meeting.ModeMeeting})
	if err != nil {
		t.Fatal(err)
	}
	if err := m.Finish(ctx, id); err != nil {
		t.Fatal(err)
	}
	// It ended at once with nothing heard: it asks, and the user keeps it.
	if err := m.Save(ctx, id); err != nil {
		t.Fatal(err)
	}
	<-summarized
	meeting.WaitCompressForTest(m)
	if got := names(t, filepath.Join(root, "meetings", id)); !slices.Equal(got, []string{"mic.m4a", "system.m4a"}) {
		t.Fatalf("folder %v, want the recording kept as M4A", got)
	}
}

// emptyChat answers every request with an empty list: no corrections, and
// a summary that fails to parse.
type emptyChat struct{}

func (emptyChat) Chat(context.Context, llm.Request) (llm.Response, error) {
	return llm.Response{Text: "[]"}, nil
}

// With history off the meeting asks; kept, its recording is compressed too.
func TestSaveCompressesWithoutHistory(t *testing.T) {
	ctx := context.Background()
	root := t.TempDir()
	db, err := sqlitestore.Open(ctx, filepath.Join(root, "db"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { db.Close() })
	aac := &fakeAAC{}
	m := meeting.NewManager(meeting.Config{
		Mic:       newFakeAudio(tonePCM(rateSamples(time.Second))),
		Store:     db.Meetings(),
		Dir:       filepath.Join(root, "meetings"),
		Privacy:   func() settings.Privacy { return settings.Privacy{} },
		Settings:  func() settings.Meeting { return settings.Meeting{NoAutoSummary: true} },
		FreeSpace: func(string) (int64, error) { return meeting.DiskMinStartBytes() + 1, nil },
		Compress:  aac.encode,
	})
	id, err := m.Start(ctx, meeting.StartRequest{Mode: meeting.ModeRecording})
	if err != nil {
		t.Fatal(err)
	}
	if err := m.Finish(ctx, id); err != nil {
		t.Fatal(err)
	}
	if err := m.Save(ctx, id); err != nil {
		t.Fatal(err)
	}
	meeting.WaitCompressForTest(m)
	if got := names(t, filepath.Join(root, "meetings", id)); !slices.Equal(got, []string{"mic.m4a"}) {
		t.Fatalf("folder %v, want the recording kept as M4A", got)
	}
}
