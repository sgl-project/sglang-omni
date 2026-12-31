package main

import (
	"context"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/llm"
	"github.com/sgl-project/sglang-omni/Voxt/internal/local"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// histRetry is a failed entry whose recording was kept for a retry.
const histRetry = "01HIST0000000000000000RTY1"

// seedRetryEntry writes histRetry and its recording (a second of tone):
// recognition took too long on a long dictation, the recording kept for
// a week.
func seedRetryEntry(t *testing.T, a *app) store.Entry {
	t.Helper()
	hs := a.lib.store.History()
	pcm := make([]byte, asr.SampleRate*2)
	for i := 0; i < len(pcm); i += 2 {
		pcm[i+1] = byte(int8(40 * ((i/64)%2*2 - 1)))
	}
	if err := os.MkdirAll(hs.AudioDir(), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(hs.AudioDir(), histRetry+".wav"), asr.WAV(pcm, asr.SampleRate), 0o644); err != nil {
		t.Fatal(err)
	}
	e := store.Entry{
		ID: histRetry, Kind: store.KindTranscribe, CreatedAt: time.Now().Add(-2 * time.Minute), Status: store.StatusFailed,
		AppBundle: "com.apple.Notes", AppName: "Notes", Error: "asr : timeout: no result within 5m51s (4m51s of audio)",
		ASRProvider: "asr.accurate", ASRModel: "asr.accurate", AudioMS: 291500, ASRMS: 351000, TotalMS: 352000,
		Audio: histRetry + ".wav", AudioUntil: time.Date(2026, 10, 24, 20, 54, 0, 0, time.Local),
	}
	if err := hs.Put(context.Background(), e); err != nil {
		t.Fatal(err)
	}
	return e
}

// retryApp is a test app whose speech model writes text, and the
// transcriptions it got.
func retryApp(t *testing.T, text string) (*app, *ui.Tester, *fakeTranscriptions) {
	t.Helper()
	tr := &fakeTranscriptions{text: text}
	old := newLocalServices
	newLocalServices = func(*app) local.Services { return &fakeLocal{ASRP: tr} }
	t.Cleanup(func() { newLocalServices = old })
	a, _, tt := newTestApp(t)
	a.updateSettings(func(s *settings.Settings) { s.Features.Transcribe.Enhance = false })
	return a, tt, tr
}

// TestHistoryRetryRow: a failed entry with a recording says it can be
// retried, and has Retry on its row under the pointer. Retry makes it again in place: its text, status and time, the recording kept
// only for it gone.
func TestHistoryRetryRow(t *testing.T) {
	a, tt, tr := retryApp(t, "Recovered dictation.")
	seedHistory(t, a)
	seedRetryEntry(t, a)
	a.navigate("/history")
	frames(tt)
	retryRow := "Transcribe in Notes, 2 min ago · Can retry"
	if !hasExact(tt, retryRow) || slices.Contains(tt.AccessLabels(), "Retry “Nothing came through”") {
		t.Fatalf("rows: %q", firstTexts(tt))
	}
	// While it runs, the row says what it does.
	a.hist.retry = entryRetry{id: histRetry, stage: session.Composing}
	if !has(tt, "Cleaning up…") {
		t.Errorf("no progress on the row: %q", firstTexts(tt))
	}
	a.hist.retry = entryRetry{}
	frames(tt)
	rect, _ := tt.Find(retryRow)
	tt.Move(rect.X+rect.W/2, rect.Y+rect.H/2)
	frames(tt)
	clickControl(t, tt, "Retry “Nothing came through”")
	if tr.count() != 1 {
		t.Fatalf("%d transcriptions", tr.count())
	}
	a.loadHistory()
	if !has(tt, "Recovered dictation.") || hasExact(tt, retryRow) || !hasPrefix(tt, "Recognised again in") {
		t.Fatalf("after Retry: %q", firstTexts(tt))
	}
	e, err := a.lib.store.History().Get(context.Background(), histRetry)
	if err != nil || e.Status != store.StatusDone || e.Result != "Recovered dictation." || e.Error != "" || e.Audio != "" || !e.AudioUntil.IsZero() {
		t.Fatalf("entry %+v %v", e, err)
	}
	if _, err := os.Stat(filepath.Join(a.lib.store.History().AudioDir(), histRetry+".wav")); !os.IsNotExist(err) {
		t.Errorf("the recording kept for the retry is still there: %v", err)
	}
	if len(a.hist.list) != 5 {
		t.Errorf("entries %v: a retry adds none", historyIDs(a))
	}
}

// deletedMeanwhile is a speech model during whose work the user deletes
// the entry.
type deletedMeanwhile struct {
	*fakeTranscriptions
	remove func()
	err    error
}

func (f *deletedMeanwhile) Transcribe(ctx context.Context, req asr.FileRequest) (asr.Result, error) {
	f.remove()
	if f.err != nil {
		return asr.Result{}, f.err
	}
	return f.fakeTranscriptions.Transcribe(ctx, req)
}

// TestHistoryRetryDeleted: an entry deleted while its retry runs stays
// deleted, whether the retry then succeeds or fails; it used to come back.
func TestHistoryRetryDeleted(t *testing.T) {
	for name, modelErr := range map[string]error{"succeeds": nil, "fails": &asr.Error{Kind: asr.KindTimeout}} {
		t.Run(name, func(t *testing.T) {
			model := &deletedMeanwhile{fakeTranscriptions: &fakeTranscriptions{text: "Deleted words."}, err: modelErr}
			old := newLocalServices
			newLocalServices = func(*app) local.Services { return &fakeLocal{ASRP: model} }
			t.Cleanup(func() { newLocalServices = old })
			a, _, tt := newTestApp(t)
			seedRetryEntry(t, a)
			a.navigate("/history")
			frames(tt)
			model.remove = func() { a.deleteHistoryEntry(histRetry) }
			a.retryHistoryEntry(histRetry)
			frames(tt)
			if list, err := a.lib.store.History().List(context.Background(), store.HistoryQuery{}); err != nil || len(list) != 0 {
				t.Errorf("the deleted entry is back: %+v, %v", list, err)
			}
			if hasPrefix(tt, "Retry failed") || hasPrefix(tt, "Recognised again") || a.hist.retry.id != "" {
				t.Errorf("after the retry: %q, retry %+v", firstTexts(tt), a.hist.retry)
			}
		})
	}
}

// unknownModel is a service that does not know the language model.
type unknownModel struct{ *fakeChat }

func (unknownModel) Chat(_ context.Context, req llm.Request) (llm.Response, error) {
	return llm.Response{}, llm.HTTPError(fakeLLMModel.ID, req.Model, 404, "model not found", 0)
}

// TestHistoryRetryModelNotFound: a retry whose language model the service
// does not know (404) says that it failed; only a deleted entry's is silent.
func TestHistoryRetryModelNotFound(t *testing.T) {
	old := newLocalServices
	newLocalServices = func(*app) local.Services {
		return &fakeLocal{ASRP: &fakeTranscriptions{text: "Good morning."}, Chat: &llm.Client{Backend: unknownModel{&fakeChat{}}}}
	}
	t.Cleanup(func() { newLocalServices = old })
	a, _, tt := newTestApp(t)
	e := seedRetryEntry(t, a)
	e.Kind, e.TargetLang = store.KindTranslate, "zh-Hans"
	if err := a.lib.store.History().Put(context.Background(), e); err != nil {
		t.Fatal(err)
	}
	a.navigate("/history")
	frames(tt)
	a.retryHistoryEntry(histRetry)
	frames(tt)
	if !hasPrefix(tt, "Retry failed") {
		t.Errorf("a 404 says nothing: %q", firstTexts(tt))
	}
}

// TestHistoryRetryDetail: the details of a failed entry with a recording
// say how long the recording is kept and offer Retry; a done entry with
// a recording offers Transcribe again; a failed one without, nothing.
// The menu has the same action.
func TestHistoryRetryDetail(t *testing.T) {
	a, tt, tr := retryApp(t, "Again.")
	seedHistory(t, a)
	seedRetryEntry(t, a)
	a.navigate("/history")
	retries := func() int {
		frames(tt)
		n := 0
		for _, s := range tt.Texts() {
			if s == "Retry" {
				n++
			}
		}
		return n
	}
	a.histUI.sel = histInserted
	row := retries()
	if row != 0 {
		t.Errorf("Retry shows away from the pointer: %q", firstTexts(tt))
	}
	a.histUI.sel = histRetry
	frames(tt)
	if !hasPrefix(tt, "The recording is kept until ") || !has(tt, "asr : timeout: no result within 5m51s (4m51s of audio)") {
		t.Errorf("no retention line: %q", tt.Texts())
	}
	if n := retries(); n != 1 {
		t.Errorf("Retry %d times with the details", n)
	}
	got := openMenu(t, tt, "Nothing came through")
	if !slices.Contains(got, "Retry") {
		t.Fatalf("menu %q", got)
	}
	choose(t, tt, "Retry")
	if tr.count() != 1 {
		t.Fatalf("%d transcriptions", tr.count())
	}

	// A done entry: Transcribe again; its file is gone here, which it says.
	a.histUI.sel = histInserted
	frames(tt)
	if got := openMenu(t, tt, "Let's move the design review to Thursday afternoon."); !slices.Contains(got, "Transcribe again") {
		t.Errorf("menu %q", got)
	}
	tt.CloseMenu()
	openMenu(t, tt, "Let's move the design review to Thursday afternoon.")
	choose(t, tt, "Transcribe again")
	if !has(tt, "The recording is gone.") || tr.count() != 1 {
		t.Errorf("a missing file: %q, %d transcriptions", firstTexts(tt), tr.count())
	}
	if e, _ := a.lib.store.History().Get(context.Background(), histInserted); e.Status != store.StatusDone || e.Result == "Again." {
		t.Errorf("the entry changed: %+v", e)
	}

	a.histUI.sel = histFailed
	frames(tt)
	if hasExact(tt, "Retry") || hasExact(tt, "Transcribe again") {
		t.Errorf("a failed entry without a recording offers a retry: %q", firstTexts(tt))
	}
	for _, s := range tt.Texts() {
		if strings.HasPrefix(s, "The recording is kept") {
			t.Errorf("retention line without a recording: %q", s)
		}
	}
}

// TestRetryNotice: a failed recognition whose entry kept the recording
// offers Retry in the overlay's notice: it opens the entry in History and
// retries it.
func TestRetryNotice(t *testing.T) {
	a, tt, tr := retryApp(t, "From the notice.")
	e := seedRetryEntry(t, a)
	text, _, _ := sessionProblemText(&session.Problem{Code: session.ProblemASR, Err: &asr.Error{Kind: asr.KindTimeout}})
	a.notice = &sessionNotice{text: text, action: actionRetry, entry: e.ID}
	if got := noticeActionLabelFor(i18n.CurrentTranslator(), actionRetry); got != "Retry" {
		t.Errorf("label %q", got)
	}
	a.noticeAction(actionRetry)
	frames(tt)
	if a.router.Path() != "/history" || a.histUI.sel != histRetry || tr.count() != 1 {
		t.Fatalf("path %s, selected %q, %d transcriptions", a.router.Path(), a.histUI.sel, tr.count())
	}
	if got, _ := a.lib.store.History().Get(context.Background(), histRetry); got.Result != "From the notice." {
		t.Errorf("entry %+v", got)
	}
}

// snapshotHistoryRetry saves History with a failed entry that kept its
// recording (Retry on its row) above one that did not (Failed), and its
// details; then the entry goes, so that the later snapshots are as before.
func snapshotHistoryRetry(a *app, save func(string)) {
	hs := a.lib.store.History()
	e := store.Entry{
		ID: histRetry, Kind: store.KindTranscribe, CreatedAt: time.Now().Add(-2 * time.Minute), Status: store.StatusFailed,
		AppBundle: "com.apple.Notes", AppName: "Notes", Error: "asr : timeout: no result within 5m51s (4m51s of audio)",
		ASRProvider: "asr.accurate", ASRModel: "asr.accurate", AudioMS: 291500, ASRMS: 351000, TotalMS: 352000,
		Audio: histRetry + ".wav", AudioUntil: time.Date(2026, 10, 24, 20, 54, 0, 0, time.Local),
	}
	_ = hs.Put(context.Background(), e)
	a.loadHistory()
	save("history-retry")
	a.histUI.sel = histRetry
	save("history-retry-detail")
	a.histUI.sel = ""
	_ = hs.Delete(context.Background(), histRetry)
	a.historyChanged()
	a.loadHistory()
}

// TestHistoryRetryDraft: while a retry's language model writes, the
// details' Result shows its answer so far in place of the old one, until
// the retry is over.
func TestHistoryRetryDraft(t *testing.T) {
	a, tt, _ := retryApp(t, "Again.")
	seedHistory(t, a)
	seedRetryEntry(t, a)
	a.navigate("/history")
	a.histUI.sel = histInserted
	a.hist.retry = entryRetry{id: histInserted, stage: session.Composing, draft: "Let's move the design review to"}
	frames(tt)
	if !hasExact(tt, "Let's move the design review to") {
		t.Errorf("while it writes: %q", firstTexts(tt))
	}
	a.hist.retry = entryRetry{}
	frames(tt)
	if hasExact(tt, "Let's move the design review to") {
		t.Errorf("after the retry: %q", firstTexts(tt))
	}
}
