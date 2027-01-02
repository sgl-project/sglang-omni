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

type importSummaryChat struct {
	prompts []string
	cancel  context.CancelFunc
}

func (c *importSummaryChat) Chat(_ context.Context, req llm.Request) (llm.Response, error) {
	last := req.Messages[len(req.Messages)-1].Content
	if !strings.Contains(last, "Transcript:") {
		return llm.Response{Text: last}, nil // correction: keep every synthetic line
	}
	c.prompts = append(c.prompts, last)
	if c.cancel != nil {
		c.cancel()
		return llm.Response{}, context.Canceled
	}
	return llm.Response{Text: `{"title":"Imported sync","body":"Summary body","todos":["Follow up"]}`}, nil
}

func importManager(t testing.TB, prefs settings.Meeting, d asr.Diarizer, chat meeting.SummaryChat) (*meeting.Manager, store.Meetings, string) {
	t.Helper()
	ctx := context.Background()
	db, err := sqlitestore.Open(ctx, filepath.Join(t.TempDir(), "db"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { db.Close() })
	dir := filepath.Join(t.TempDir(), "meetings")
	file := &seqFileASR{texts: []string{"plain text"}}
	cfg := meeting.Config{
		Store:    db.Meetings(),
		Dir:      dir,
		Settings: func() settings.Meeting { return prefs },
		Privacy:  func() settings.Privacy { return settings.Privacy{KeepHistory: true} },
		ASR: func(context.Context, meeting.Source) (meeting.TrackASR, error) {
			return meeting.TrackASR{Caps: file.Caps(), File: file}, nil
		},
	}
	if d != nil {
		cfg.Diarizer = func(context.Context) (asr.Diarizer, error) { return d, nil }
	} else {
		cfg.DiarizerReady = func() bool { return false }
	}
	if chat != nil {
		cfg.LLM = func(context.Context, string) (meeting.SummaryChat, error) { return chat, nil }
	}
	return meeting.NewManager(cfg), db.Meetings(), dir
}

func writeImportWAV(t testing.TB, path string) {
	t.Helper()
	// Two synthetic voices: alternating tones, never a real meeting recording.
	pcm := make([]byte, 2*asr.SampleRate*4)
	for i := 0; i < len(pcm)/2; i++ {
		voice := byte(40 + i/(asr.SampleRate/2)%3*30)
		pcm[i*2], pcm[i*2+1] = voice, voice
	}
	if err := os.WriteFile(path, asr.WAV(pcm, asr.SampleRate), 0o644); err != nil {
		t.Fatal(err)
	}
}

func TestImportDiarizesCorrectsAndSummarizes(t *testing.T) {
	chat := &importSummaryChat{}
	diarizer := &fakeDiarizer{result: asr.Result{Segments: []asr.SpeakerSegment{
		{Start: 0, End: time.Second, Speaker: "S01", Text: "first voice"},
		{Start: time.Second, End: 2 * time.Second, Speaker: "S02", Text: "second voice"},
	}}}
	// Import always needs its speaker pass, even when live speaker labels and
	// the live final pass are switched off in Meeting settings.
	mgr, repo, dir := importManager(t, settings.Meeting{NoFinalPass: true, Prompt: "Focus on decisions."}, diarizer, chat)
	decoded := false
	var progress []float64
	id, err := mgr.Import(context.Background(), meeting.ImportRequest{
		Name: "Weekly sync", CreatedAt: time.Date(2026, 12, 28, 20, 0, 0, 0, time.UTC),
		Decode: func(_ context.Context, wavPath string) error {
			decoded = true
			writeImportWAV(t, wavPath)
			return nil
		},
	}, func(p float64) { progress = append(progress, p) })
	if err != nil {
		t.Fatal(err)
	}
	if !decoded || id == "" || len(diarizer.requests) != 1 {
		t.Fatalf("decoded=%v id=%q diarizer requests=%d", decoded, id, len(diarizer.requests))
	}
	stored, segments, err := repo.Meeting(context.Background(), id)
	if err != nil {
		t.Fatal(err)
	}
	if stored.Status != store.MeetingDone || stored.Mode != store.MeetingModeImport || stored.Title != "Imported sync" {
		t.Fatalf("imported meeting: %+v", stored)
	}
	if len(segments) != 2 || segments[0].Speaker != "s1" || segments[1].Speaker != "s2" {
		t.Fatalf("speaker segments: %+v", segments)
	}
	if len(chat.prompts) != 1 || !strings.Contains(chat.prompts[0], "Focus on decisions.") {
		t.Fatalf("the user's summary instructions did not reach the existing prompt: %q", chat.prompts)
	}
	summary, ok := meeting.ParseStoredSummary(stored.Summary)
	if !ok || summary.Body != "Summary body" || len(summary.Todos) != 1 {
		t.Fatalf("summary: %+v, ok=%v", summary, ok)
	}
	if len(progress) == 0 || progress[len(progress)-1] != 1 {
		t.Fatalf("progress: %v", progress)
	}
	if _, err := os.Stat(filepath.Join(dir, id)); !os.IsNotExist(err) {
		t.Fatalf("ordinary audio retention was not applied: %v", err)
	}
}

func TestImportDecodeFailureLeavesNoHalfMeeting(t *testing.T) {
	mgr, repo, dir := importManager(t, settings.Meeting{}, nil, nil)
	id, err := mgr.Import(context.Background(), meeting.ImportRequest{
		Name: "notes.txt", CreatedAt: time.Now(),
		Decode: func(context.Context, string) error { return errors.New("not an audio or video file") },
	}, nil)
	if err == nil || id != "" {
		t.Fatalf("id=%q err=%v", id, err)
	}
	list, listErr := repo.ListMeetings(context.Background(), store.MeetingQuery{})
	entries, readErr := os.ReadDir(dir)
	if listErr != nil || readErr != nil || len(list) != 0 || len(entries) != 0 {
		t.Fatalf("meetings=%d entries=%d errors=%v/%v", len(list), len(entries), listErr, readErr)
	}
}

func TestImportWithoutDiarizerDoesNotFallBackToPlainText(t *testing.T) {
	mgr, repo, _ := importManager(t, settings.Meeting{}, nil, nil)
	id, err := mgr.Import(context.Background(), meeting.ImportRequest{
		Name: "talk.m4a", CreatedAt: time.Now(), Decode: func(_ context.Context, wavPath string) error {
			writeImportWAV(t, wavPath)
			return nil
		},
	}, nil)
	if !errors.Is(err, meeting.ErrNoDiarizer) || id == "" {
		t.Fatalf("id=%q err=%v, want ErrNoDiarizer with a resumable meeting", id, err)
	}
	stored, segments, readErr := repo.Meeting(context.Background(), id)
	if readErr != nil || stored.Status != store.MeetingInterrupted || len(segments) != 0 {
		t.Fatalf("meeting=%+v segments=%d err=%v", stored, len(segments), readErr)
	}
}

func TestImportCancelDuringDecodeCanContinue(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	diarizer := &fakeDiarizer{result: asr.Result{Segments: []asr.SpeakerSegment{
		{Start: 0, End: time.Second, Speaker: "S01", Text: "first voice"},
	}}}
	mgr, repo, dir := importManager(t, settings.Meeting{NoAutoSummary: true}, diarizer, nil)
	id, err := mgr.Import(ctx, meeting.ImportRequest{
		Name: "cancel.m4a", CreatedAt: time.Now(), Decode: func(_ context.Context, wavPath string) error {
			writeImportWAV(t, wavPath)
			cancel()
			return ctx.Err()
		},
	}, nil)
	if !errors.Is(err, context.Canceled) || id == "" {
		t.Fatalf("id=%q err=%v", id, err)
	}
	stored, _, readErr := repo.Meeting(context.Background(), id)
	if readErr != nil || stored.Status != store.MeetingInterrupted {
		t.Fatalf("cancelled meeting: %+v, %v", stored, readErr)
	}
	if _, err := os.Stat(filepath.Join(dir, id, "system.wav")); err != nil {
		t.Fatalf("the decoded WAV needed by Continue processing is missing: %v", err)
	}
	if err := mgr.Reprocess(context.Background(), id); err != nil {
		t.Fatalf("Continue processing: %v", err)
	}
	stored, segments, _ := repo.Meeting(context.Background(), id)
	if stored.Status != store.MeetingDone || len(segments) != 1 || segments[0].Speaker != "s1" {
		t.Fatalf("continued meeting: %+v, %+v", stored, segments)
	}
}

func TestImportCancelDuringSummaryKeepsWAV(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	chat := &importSummaryChat{cancel: cancel}
	diarizer := &fakeDiarizer{result: asr.Result{Segments: []asr.SpeakerSegment{
		{Start: 0, End: time.Second, Speaker: "S01", Text: "first voice"},
	}}}
	mgr, repo, dir := importManager(t, settings.Meeting{}, diarizer, chat)
	id, err := mgr.Import(ctx, meeting.ImportRequest{
		Name: "cancel-summary.m4a", CreatedAt: time.Now(), Decode: func(_ context.Context, wavPath string) error {
			writeImportWAV(t, wavPath)
			return nil
		},
	}, nil)
	if !errors.Is(err, context.Canceled) || id == "" {
		t.Fatalf("id=%q err=%v", id, err)
	}
	stored, _, _ := repo.Meeting(context.Background(), id)
	if stored.Status != store.MeetingInterrupted {
		t.Fatalf("summary cancellation left %s, want interrupted", stored.Status)
	}
	if _, err := os.Stat(filepath.Join(dir, id, "system.wav")); err != nil {
		t.Fatalf("WAV needed to finish the summary later: %v", err)
	}
}

func TestRecoverMarksAnInterruptedImportReadyToContinue(t *testing.T) {
	diarizer := &fakeDiarizer{result: asr.Result{Segments: []asr.SpeakerSegment{
		{Start: 0, End: time.Second, Speaker: "S01", Text: "recovered voice"},
	}}}
	mgr, repo, dir := importManager(t, settings.Meeting{NoAutoSummary: true}, diarizer, nil)
	created, err := repo.CreateMeeting(context.Background(), store.Meeting{
		ID: "crashed", CreatedAt: time.Now(), Status: store.MeetingFinishing,
		Mode: store.MeetingModeImport, Title: "crashed", Audio: "crashed",
	})
	if err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(filepath.Join(dir, created.ID), 0o755); err != nil {
		t.Fatal(err)
	}
	writeImportWAV(t, filepath.Join(dir, created.ID, "system.wav"))
	recovered, err := mgr.Recover(context.Background())
	if err != nil || len(recovered) != 1 || recovered[0].Status != store.MeetingInterrupted {
		t.Fatalf("Recover: %+v err=%v", recovered, err)
	}
	if err := mgr.Reprocess(context.Background(), created.ID); err != nil {
		t.Fatalf("Continue after a crash: %v", err)
	}
	stored, segments, _ := repo.Meeting(context.Background(), created.ID)
	if stored.Status != store.MeetingDone || len(segments) != 1 || segments[0].Speaker != "s1" {
		t.Fatalf("recovered meeting: %+v segments=%+v", stored, segments)
	}
}

func TestImportAndLiveMeetingExcludeEachOther(t *testing.T) {
	ctx := context.Background()
	db, err := sqlitestore.Open(ctx, filepath.Join(t.TempDir(), "db"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { db.Close() })
	file := &seqFileASR{texts: []string{"live"}}
	diarizer := &fakeDiarizer{result: asr.Result{Segments: []asr.SpeakerSegment{
		{Start: 0, End: time.Second, Speaker: "S01", Text: "imported"},
	}}}
	mic := newFakeAudio(tonePCM(rateSamples(time.Second)))
	mgr := meeting.NewManager(meeting.Config{
		Mic: mic, System: newFakeAudio(nil), Store: db.Meetings(), Dir: filepath.Join(t.TempDir(), "meetings"),
		Settings: func() settings.Meeting { return settings.Meeting{NoAutoSummary: true} },
		Privacy:  func() settings.Privacy { return settings.Privacy{KeepHistory: true} },
		ASR: func(context.Context, meeting.Source) (meeting.TrackASR, error) {
			return meeting.TrackASR{Caps: file.Caps(), File: file}, nil
		},
		Diarizer: func(context.Context) (asr.Diarizer, error) { return diarizer, nil },
	})
	liveID, err := mgr.Start(ctx, meeting.StartRequest{Mode: meeting.ModeMeeting})
	if err != nil {
		t.Fatal(err)
	}
	if id, err := mgr.Import(ctx, meeting.ImportRequest{Name: "busy.m4a"}, nil); !errors.Is(err, meeting.ErrBusy) || id != "" {
		t.Fatalf("import during a live meeting: id=%q err=%v", id, err)
	}
	if err := mgr.Discard(ctx, liveID); err != nil {
		t.Fatal(err)
	}

	importCtx, cancel := context.WithCancel(context.Background())
	decoding := make(chan struct{})
	imported := make(chan error, 1)
	go func() {
		_, err := mgr.Import(importCtx, meeting.ImportRequest{
			Name: "import.m4a", CreatedAt: time.Now(), Decode: func(ctx context.Context, wavPath string) error {
				writeImportWAV(t, wavPath)
				close(decoding)
				<-ctx.Done()
				return ctx.Err()
			},
		}, nil)
		imported <- err
	}()
	<-decoding
	if _, err := mgr.Start(ctx, meeting.StartRequest{Mode: meeting.ModeMeeting}); !errors.Is(err, meeting.ErrBusy) {
		t.Fatalf("live meeting during an import: %v", err)
	}
	cancel()
	if err := <-imported; !errors.Is(err, context.Canceled) {
		t.Fatalf("cancelled import: %v", err)
	}
}

func TestImportRefusedWithoutHistory(t *testing.T) {
	ctx := context.Background()
	db, err := sqlitestore.Open(ctx, filepath.Join(t.TempDir(), "db"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { db.Close() })
	mgr := meeting.NewManager(meeting.Config{
		Store:    db.Meetings(),
		Dir:      filepath.Join(t.TempDir(), "meetings"),
		Settings: func() settings.Meeting { return settings.Meeting{} },
		Privacy:  func() settings.Privacy { return settings.Privacy{KeepHistory: false} },
	})
	id, err := mgr.Import(ctx, meeting.ImportRequest{Name: "talk.m4a"}, nil)
	if !errors.Is(err, meeting.ErrNoHistory) || id != "" {
		t.Fatalf("id=%q err=%v", id, err)
	}
}

// boundedImportDiarizer answers without retaining every request's PCM: the
// benchmark measures the import, not the fake model's request history.
type boundedImportDiarizer struct {
	calls    int
	maxAudio int
}

func (d *boundedImportDiarizer) Caps() asr.Caps { return asr.Caps{File: true} }

func (d *boundedImportDiarizer) Diarize(_ context.Context, req asr.FileRequest) (asr.Result, error) {
	d.calls++
	d.maxAudio = max(d.maxAudio, len(req.Audio))
	return asr.Result{Segments: []asr.SpeakerSegment{{
		Start: 0, End: time.Second, Speaker: "S01", Text: "synthetic speaker",
	}}}, nil
}

// Run explicitly with: go test -run '^$' -bench BenchmarkImportTwoHourSynthetic -benchtime=1x ./internal/meeting
// It uses two hours of generated PCM and no real meeting recording.
func BenchmarkImportTwoHourSynthetic(b *testing.B) {
	pcm := tonePCM(rateSamples(2 * time.Hour))
	b.ReportAllocs()
	for i := 0; i < b.N; i++ {
		b.StopTimer()
		d := &boundedImportDiarizer{}
		mgr, _, _ := importManager(b, settings.Meeting{NoAutoSummary: true}, d, nil)
		b.StartTimer()
		id, err := mgr.Import(context.Background(), meeting.ImportRequest{
			Name: "two-hours.m4a", CreatedAt: time.Now(), Decode: func(_ context.Context, wavPath string) error {
				return os.WriteFile(wavPath, asr.WAV(pcm, asr.SampleRate), 0o644)
			},
		}, nil)
		if err != nil || id == "" {
			b.Fatalf("two-hour import: id=%q err=%v", id, err)
		}
		if d.calls < 60 || d.maxAudio > rateSamples(2*time.Minute+time.Second)*2 {
			b.Fatalf("diarizer calls=%d largest request=%d bytes; want bounded two-minute requests", d.calls, d.maxAudio)
		}
	}
}
