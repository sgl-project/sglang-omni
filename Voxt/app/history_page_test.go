package main

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/core"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// Sample history entries (seedHistory), newest first.
const (
	histInserted = "01HIST0000000000000000INS1" // done, inserted, with LLM and a recording
	histCard     = "01HIST0000000000000000CRD1" // done, left in the answer card (Chinese)
	histFailed   = "01HIST0000000000000000FAI1" // failed: the speech model did not answer
	histCopied   = "01HIST0000000000000000CPY1" // done, copied from the card
)

// seedHistory writes sample entries to the app's history: what the
// History page's tests and snapshots show.
func seedHistory(t *testing.T, a *app) {
	t.Helper()
	now := time.Now()
	for _, e := range []store.Entry{
		{
			ID: histInserted, Kind: store.KindTranscribe, CreatedAt: now.Add(-5 * time.Minute), Status: store.StatusDone,
			AppBundle: "com.apple.Notes", AppName: "Notes",
			RawText:     "um so let's move the design review to thursday afternoon and I'll send the new agenda tonight",
			Result:      "Let's move the design review to Thursday afternoon.\nI'll send the new agenda tonight.",
			Delivery:    "insert",
			ASRProvider: "asr.accurate", ASRModel: "asr.accurate", LLMProvider: "llm.balanced", LLMModel: "llm.balanced",
			AudioMS: 7400, ASRMS: 620, LLMMS: 1180, TotalMS: 9350, Audio: histInserted + ".wav",
			DSP: "highpass+level", GainDB: 7.5,
		},
		{
			ID: histCard, Kind: store.KindTranscribe, CreatedAt: now.Add(-42 * time.Minute), Status: store.StatusDone,
			AppBundle: "com.tinyspeck.slackmacgap", AppName: "Slack",
			RawText:     "明天上午十点的站会改到线上 链接我稍后发群里",
			Result:      "明天上午十点的站会改到线上，链接我稍后发到群里。",
			Delivery:    "card",
			ASRProvider: "asr.fast", ASRModel: "asr.fast",
			AudioMS: 4100, ASRMS: 380, TotalMS: 4620,
		},
		{
			ID: histFailed, Kind: store.KindTranscribe, CreatedAt: now.Add(-3 * time.Hour), Status: store.StatusFailed,
			AppBundle: "com.apple.Safari", AppName: "Safari", URLHost: "github.com",
			Error:       "asr.accurate: the speech server stopped answering (15s)",
			ASRProvider: "asr.accurate", ASRModel: "asr.accurate",
			AudioMS: 12800, ASRMS: 30000, TotalMS: 42900,
		},
		{
			ID: histCopied, Kind: store.KindTranscribe, CreatedAt: now.Add(-50 * time.Hour), Status: store.StatusDone,
			AppBundle: "com.apple.mail", AppName: "Mail",
			RawText:     "hi Anna thanks for the quick turnaround on the contract the changes look good to me",
			Result:      "Hi Anna, thanks for the quick turnaround on the contract. The changes look good to me.",
			Delivery:    "copy",
			ASRProvider: "asr.fast", ASRModel: "asr.fast", LLMProvider: "llm.balanced", LLMModel: "llm.balanced",
			AudioMS: 5200, ASRMS: 1450, LLMMS: 940, TotalMS: 7720,
		},
	} {
		if err := a.lib.store.History().Put(context.Background(), e); err != nil {
			t.Fatal(err)
		}
	}
}

// Translate and Rewrite entries (seedWriteHistory).
const (
	histTranslated = "01HIST0000000000000000TRL1" // speech into English, inserted
	histTransSel   = "01HIST0000000000000000TRL2" // a selection on a web page into Chinese, in the card
	histRewritten  = "01HIST0000000000000000RWR1" // the selection rewritten
	histWritten    = "01HIST0000000000000000RWR2" // written from scratch, long: in the card
)

// seedWriteHistory writes Translate and Rewrite entries.
func seedWriteHistory(t *testing.T, a *app) {
	t.Helper()
	now := time.Now()
	for _, e := range []store.Entry{
		{
			ID: histTranslated, Kind: store.KindTranslate, CreatedAt: now.Add(-8 * time.Minute), Status: store.StatusDone,
			AppBundle: "com.tinyspeck.slackmacgap", AppName: "Slack",
			RawText: "嗯 帮我跟他们说 周四下午的评审改到周五上午", Result: "Let them know the Thursday afternoon review moves to Friday morning.",
			TargetLang: "en", Delivery: "insert",
			ASRProvider: "asr.accurate", ASRModel: "asr.accurate", LLMProvider: "llm.balanced", LLMModel: "llm.balanced",
			AudioMS: 4300, ASRMS: 520, LLMMS: 1340, TotalMS: 6400,
		},
		{
			ID: histTransSel, Kind: store.KindTranslate, CreatedAt: now.Add(-2 * time.Hour), Status: store.StatusDone,
			AppBundle: "com.google.Chrome", AppName: "Google Chrome", URLHost: "go.dev",
			SourceText: "A goroutine is a lightweight thread managed by the Go runtime.",
			Result:     "goroutine 是由 Go 运行时管理的轻量级线程。", TargetLang: "zh-Hans", Delivery: "card",
			LLMProvider: "llm.balanced", LLMModel: "llm.balanced", LLMMS: 980, TotalMS: 1100,
		},
		{
			ID: histRewritten, Kind: store.KindRewrite, CreatedAt: now.Add(-20 * time.Minute), Status: store.StatusDone,
			AppBundle: "com.apple.mail", AppName: "Mail",
			PromptText: "make it more formal and shorter",
			SourceText: "hey, the release slips to thursday because the tests are still running, sorry!",
			Result:     "Apologies: the release moves to Thursday while the tests finish.", Delivery: "insert",
			ASRProvider: "asr.accurate", ASRModel: "asr.accurate", LLMProvider: "llm.balanced", LLMModel: "llm.balanced",
			AudioMS: 2600, ASRMS: 410, LLMMS: 1650, TotalMS: 4900,
		},
		{
			ID: histWritten, Kind: store.KindRewrite, CreatedAt: now.Add(-26 * time.Hour), Status: store.StatusDone,
			AppBundle: "com.apple.Notes", AppName: "Notes",
			PromptText:  "写一段两百字的自我介绍，用于技术分享会的开场",
			Result:      "大家好，我是关伟，一名专注于桌面应用和语音交互的工程师。过去几年，我主要在做跨平台的原生界面框架……",
			Delivery:    "card",
			ASRProvider: "asr.fast", ASRModel: "asr.fast", LLMProvider: "llm.balanced", LLMModel: "llm.balanced",
			AudioMS: 5100, ASRMS: 300, LLMMS: 6200, TotalMS: 11900,
		},
	} {
		if err := a.lib.store.History().Put(context.Background(), e); err != nil {
			t.Fatal(err)
		}
	}
}

func TestHistoryRewriteTypedText(t *testing.T) {
	entry := store.Entry{Kind: store.KindRewrite, TypedText: "typed context", PromptText: "spoken instruction", Result: "Polished"}
	if got := historyEntryRawCopy(entry); got != "spoken instruction" {
		t.Errorf("raw copy %q, want the spoken instruction", got)
	}
	entry.Result = ""
	if got := historyEntryCopyText(entry); got != "spoken instruction" {
		t.Errorf("copy text %q, want the spoken instruction", got)
	}
	state := buildHistoryDetailViewState(i18n.CurrentTranslator(), historyDetailStateInput{Entry: entry}, time.Now())
	typed, mislabeled := false, false
	for _, block := range state.TextBlocks {
		if block.Title == "Typed text" && block.CopyLabel == "Copy typed text" && block.Text == "typed context" {
			typed = true
		}
		if block.Title == "You said" && block.Text == "typed context" {
			mislabeled = true
		}
	}
	if !typed || mislabeled {
		t.Errorf("typed block present %v, typed text mislabeled %v: %+v", typed, mislabeled, state.TextBlocks)
	}
	legacy := store.Entry{Kind: store.KindRewrite, RawText: "legacy question", Result: "legacy answer"}
	state = buildHistoryDetailViewState(i18n.CurrentTranslator(), historyDetailStateInput{Entry: legacy}, time.Now())
	typed, recognised := false, false
	for _, block := range state.TextBlocks {
		if block.Title == "Typed text" {
			typed = true
		}
		if block.Title == "You said" && block.Text == "legacy question" {
			recognised = true
		}
	}
	if typed || !recognised {
		t.Errorf("legacy typed %v, recognised %v: %+v", typed, recognised, state.TextBlocks)
	}
}

func TestHistoryLegacyRewriteFailedCopy(t *testing.T) {
	entry := store.Entry{Kind: store.KindRewrite, Status: store.StatusFailed, RawText: "legacy spoken text"}
	if got := historyEntryCopyText(entry); got != "legacy spoken text" {
		t.Errorf("legacy copy text %q, want the recognised text", got)
	}
	if got := historyEntryRawCopy(entry); got != "" {
		t.Errorf("legacy raw copy %q, want no duplicate of the primary copy", got)
	}
	entry.Result = "legacy answer"
	if got := historyEntryRawCopy(entry); got != "legacy spoken text" {
		t.Errorf("legacy raw copy %q, want the recognised text", got)
	}
}

// snapshotHistoryDetail renders the History page with an entry's details
// (TestSnapshots), on each tab.
func snapshotHistoryDetail(a *app, save func(string)) {
	a.navigate("/history")
	a.histUI.sel = histInserted
	save("history-detail")
	for _, tab := range []struct {
		i    int
		name string
		sel  string
	}{{2, "history-translate", histTransSel}, {3, "history-rewrite", histRewritten}, {0, "history-all", histTranslated}} {
		a.histUI.tab, a.histUI.sel = tab.i, ""
		a.loadHistory()
		save(tab.name)
		a.histUI.sel = tab.sel
		save(tab.name + "-detail")
	}
	a.histUI.tab, a.histUI.sel = 0, ""
	a.loadHistory()
	snapshotHistoryRetry(a, save) // history_retry_test.go
}

func TestHistoryTranslateAndRewrite(t *testing.T) {
	a, _, tt := newTestApp(t)
	seedHistory(t, a)
	seedWriteHistory(t, a)
	a.navigate("/history")
	a.histUI.tab, a.histUI.facts = 2, true
	a.loadHistory()
	frames(tt)
	if len(a.hist.list) != 2 || a.hist.list[0].ID != histTranslated {
		t.Fatalf("translate tab %v", historyIDs(a))
	}
	if !has(tt, "Let them know the Thursday afternoon review moves to Friday morning.") || !has(tt, "Translate in Slack, 8 min ago") {
		t.Errorf("rows %q", firstTexts(tt))
	}
	a.histUI.sel = histTransSel
	frames(tt)
	for _, s := range []string{"Selected text", "A goroutine is a lightweight thread managed by the Go runtime.", "Not typed"} {
		if !has(tt, s) {
			t.Errorf("translate detail: no %q in %q", s, firstTexts(tt))
		}
	}
	if has(tt, "You said") {
		t.Error("a selection shows a recognised text")
	}
	a.histUI.tab, a.histUI.sel = 3, histRewritten
	a.loadHistory()
	frames(tt)
	for _, s := range []string{"You said", "make it more formal and shorter", "Selected text", "Apologies: the release moves to Thursday while the tests finish."} {
		if !has(tt, s) {
			t.Errorf("rewrite detail: no %q in %q", s, firstTexts(tt))
		}
	}
	if has(tt, "Target language") {
		t.Error("a rewrite has a target language")
	}
	// The search covers the instruction and the selection.
	a.histUI.query = "formal"
	a.loadHistory()
	frames(tt)
	if len(a.hist.list) != 1 || a.hist.list[0].ID != histRewritten {
		t.Errorf("search %v", historyIDs(a))
	}
}

func TestHistoryList(t *testing.T) {
	a, _, tt := newTestApp(t)
	seedHistory(t, a)
	a.navigate("/history")
	frames(tt)
	if len(a.hist.list) != 4 || a.hist.list[0].ID != histInserted || a.hist.list[3].ID != histCopied {
		t.Fatalf("list = %v", historyIDs(a))
	}
	for _, s := range []string{
		"Let's move the design review to Thursday afternoon.", // the result's first line
		"明天上午十点的站会改到线上，链接我稍后发到群里。",
		"Nothing came through", // a failure
		"Transcribe in Notes, 5 min ago",
		"Copied, not typed", "Not typed",
	} {
		if !has(tt, s) {
			t.Errorf("the list does not show %q (texts: %q)", s, firstTexts(tt))
		}
	}
}

func TestHistoryTabs(t *testing.T) {
	a, _, tt := newTestApp(t)
	seedHistory(t, a)
	a.navigate("/history")
	a.showHistoryTab(2)
	frames(tt)
	if a.histUI.kind() != store.KindTranslate || len(a.hist.list) != 0 {
		t.Fatalf("translate tab: kind %s, %v", a.histUI.kind(), historyIDs(a))
	}
	if !has(tt, "No translations yet") {
		t.Errorf("no empty state on the Translate tab: %q", firstTexts(tt))
	}
	a.showHistoryTab(3)
	frames(tt)
	if !has(tt, "No rewrites yet") {
		t.Errorf("no empty state on the Rewrite tab: %q", firstTexts(tt))
	}
	a.showHistoryTab(1)
	frames(tt)
	if len(a.hist.list) != 4 {
		t.Fatalf("transcribe tab: %v", historyIDs(a))
	}
}

func TestHistoryAllTab(t *testing.T) {
	a, _, tt := newTestApp(t)
	a.navigate("/history")
	if a.histUI.kind() != "" || !has(tt, "No history yet") {
		t.Fatalf("empty All tab: kind %q, %q", a.histUI.kind(), firstTexts(tt))
	}
	seedHistory(t, a)
	seedWriteHistory(t, a)
	a.loadHistory()
	frames(tt)
	// Every feature's entries, newest first, each naming its feature.
	list := a.hist.list
	kinds := map[store.Kind]int{}
	for i, e := range list {
		kinds[e.Kind]++
		if i > 0 && e.CreatedAt.After(list[i-1].CreatedAt) {
			t.Errorf("not newest first at %d: %v", i, historyIDs(a))
		}
	}
	if len(list) != 8 || kinds[store.KindTranscribe] != 4 || kinds[store.KindTranslate] != 2 || kinds[store.KindRewrite] != 2 {
		t.Fatalf("All tab %v", historyIDs(a))
	}
	for _, s := range []string{"Transcribe in Notes, 5 min ago", "Translate in Slack, 8 min ago", "Rewrite in Mail, 20 min ago"} {
		if !hasPrefix(tt, s) {
			t.Errorf("no row %q in %q", s, firstTexts(tt))
		}
	}
	// The search covers every feature.
	a.histUI.query = "Thursday"
	a.loadHistory()
	frames(tt)
	kinds = map[store.Kind]int{}
	for _, e := range a.hist.list {
		kinds[e.Kind]++
	}
	if kinds[store.KindTranscribe] == 0 || kinds[store.KindTranslate] == 0 || kinds[store.KindRewrite] == 0 {
		t.Errorf("search on All %v", historyIDs(a))
	}
	a.histUI.query = "无此内容 nothing"
	a.loadHistory()
	if !has(tt, "Nothing matches “无此内容 nothing”") {
		t.Errorf("no search empty state: %q", firstTexts(tt))
	}
	// Export offers the shown entries only when they are not all of them.
	if got := historyShownLabelFor(i18n.CurrentTranslator(), a.histUI.kind(), a.histSearch()); got != "All matching “无此内容 nothing”" {
		t.Errorf("shown label with a search %q", got)
	}
	a.histUI.query = ""
	if got := historyShownLabelFor(i18n.CurrentTranslator(), a.histUI.kind(), a.histSearch()); got != "" {
		t.Errorf("shown label %q", got)
	}
	a.showHistoryTab(1)
	frames(tt)
	if len(a.hist.list) != 4 {
		t.Errorf("transcribe tab %v %q", historyIDs(a), firstTexts(tt))
	}
}

func TestHistoryEmpty(t *testing.T) {
	a, _, tt := newTestApp(t)
	a.navigate("/history")
	a.showHistoryTab(1)
	if !has(tt, "No transcriptions yet") {
		t.Fatalf("no empty state: %q", firstTexts(tt))
	}
	click(t, tt, "Set up Transcribe")
	if a.shownPath() != "/transcribe" {
		t.Errorf("page = %s", a.shownPath())
	}
}

func TestHistoryOff(t *testing.T) {
	a, _, tt := newTestApp(t)
	a.updateSettings(func(s *settings.Settings) { s.Privacy.KeepHistory = false })
	a.navigate("/history")
	if !has(tt, "History is off, so new results are not kept.") {
		t.Fatalf("no notice: %q", firstTexts(tt))
	}
}

func TestHistorySearch(t *testing.T) {
	a, _, tt := newTestApp(t)
	seedHistory(t, a)
	a.navigate("/history")
	frames(tt)
	if err := tt.Click("Search history"); err != nil {
		t.Fatal(err)
	}
	tt.Type("agenda") // full text (3 characters and more)
	frames(tt)
	if ids := historyIDs(a); len(ids) != 1 || ids[0] != histInserted {
		t.Fatalf("search agenda: %v", ids)
	}
	if has(tt, "Hi Anna, thanks for the quick turnaround on the contract. The changes look good to me.") {
		t.Error("an entry that does not match shows")
	}
	a.histUI.query = "站会" // under 3 characters: a substring
	a.loadHistory()
	if ids := historyIDs(a); len(ids) != 1 || ids[0] != histCard {
		t.Fatalf("search 站会: %v", ids)
	}
	a.histUI.query = "nothing like this"
	a.loadHistory()
	if !has(tt, "Nothing matches “nothing like this”") {
		t.Fatalf("no empty search state: %q", firstTexts(tt))
	}
	click(t, tt, "Clear search")
	if a.histUI.query != "" || len(a.hist.list) != 4 {
		t.Errorf("after Clear search: %q, %v", a.histUI.query, historyIDs(a))
	}
}

// keptInFallbackFolder puts a recording in the store's own folder while
// the chosen recordings folder is on a drive that is not connected, as a
// session does then, and returns its path. Show in Finder must find it
// there, not in the missing folder.
func keptInFallbackFolder(t *testing.T, a *app, name string) string {
	t.Helper()
	h := a.lib.store.History()
	path := filepath.Join(h.DefaultAudioDir(), name)
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, []byte("RIFF"), 0o644); err != nil {
		t.Fatal(err)
	}
	h.SetAudioDir(filepath.Join(t.TempDir(), "unplugged"))
	return path
}

func TestHistoryDetail(t *testing.T) {
	a, _, tt := newTestApp(t)
	seedHistory(t, a)
	var revealed []string
	was := revealInFinder
	revealInFinder = func(path string) { revealed = append(revealed, path) }
	t.Cleanup(func() { revealInFinder = was })
	a.navigate("/history")
	click(t, tt, "Let's move the design review to Thursday afternoon.")
	if a.histUI.sel != histInserted {
		t.Fatalf("selected %q", a.histUI.sel)
	}
	click(t, tt, "Times and settings")
	for _, s := range []string{
		"You said", "Heard by Qwen3-ASR 1.7B (8bit), polished by Qwen3.5 4B OptiQ (4bit) in 1.2 s",
		"7.4 s", "620 ms", "9.3 s", "Sound", "Hum filtered, volume +7.5 dB",
	} {
		if !has(tt, s) {
			t.Errorf("the details do not show %q (texts: %q)", s, tt.Texts())
		}
	}
	click(t, tt, "Copy result")
	if got := tt.Clipboard(); got != "Let's move the design review to Thursday afternoon.\nI'll send the new agenda tonight." {
		t.Errorf("clipboard = %q", got)
	}
	click(t, tt, "Copy recognised text")
	if got := tt.Clipboard(); got != "um so let's move the design review to thursday afternoon and I'll send the new agenda tonight" {
		t.Errorf("clipboard = %q", got)
	}
	fallback := keptInFallbackFolder(t, a, histInserted+".wav")
	chooseHistoryMenu(t, tt, i18n.Platform("Show recording in Finder", "Show recording in File Explorer"))
	if want := fallback; len(revealed) != 1 || revealed[0] != want {
		t.Errorf("revealed %v, want %s", revealed, want)
	}
	a.lib.store.History().SetAudioDir("")

	// A failed entry: why, no language model, no recording.
	click(t, tt, "Nothing came through")
	if a.histUI.sel != histFailed {
		t.Fatalf("selected %q", a.histUI.sel)
	}
	if !has(tt, "asr.accurate: the speech server stopped answering (15s)") {
		t.Errorf("no failure notice: %q", tt.Texts())
	}
	clickControl(t, tt, "More about this entry")
	if slices.Contains(tt.Menu(), i18n.Platform("Show recording in Finder", "Show recording in File Explorer")) {
		t.Error("Show in Finder without a recording")
	}
	tt.CloseMenu()
	// In a narrow window the details are a drawer, which closes.
	tt.SetSize(windowMinWidth, windowMinHeight)
	frames(tt)
	clickControl(t, tt, "Close")
	if a.histUI.sel != "" {
		t.Errorf("still selected: %q", a.histUI.sel)
	}
}

// A record of 60,000 characters (an hour's dictation, a translated article)
// lays out once when its details open; later frames reuse the layout. Its
// layout is over MyGo's ordinary cache budget, and every frame laid it out
// again, about a tenth of a second each (mygo-patches 0014).
func TestHistoryDetailLongTextLaysOutOnce(t *testing.T) {
	a, _, tt := newTestApp(t)
	tt.SetSize(1100, 720)
	unit := "So let's move the design review to Thursday afternoon. 我们把设计评审挪到周四下午。\n"
	// MyGo's text cache is the process's: a text of its own makes this run lay it out anew.
	long := []rune(fmt.Sprint(time.Now().UnixNano(), " ", strings.Repeat(unit, 60000/len([]rune(unit))+1)))[:60000]
	e := store.Entry{ID: "01LONGDETAIL", Kind: store.KindTranscribe, CreatedAt: time.Now(), Status: store.StatusDone,
		AppName: "Notes", RawText: string(long), Result: string(long), Delivery: "insert"}
	if err := a.lib.store.History().Put(context.Background(), e); err != nil {
		t.Fatal(err)
	}
	frames(tt)
	start := time.Now()
	a.navigate("/history")
	a.histUI.sel = e.ID
	frames(tt)
	open := time.Since(start)
	if !has(tt, "Entry details") {
		t.Fatalf("the details did not open: %q", firstTexts(tt))
	}
	start = time.Now()
	for i := range 10 {
		tt.Move(800, 150+float32(i)*20)
		tt.Frame()
	}
	if frame := time.Since(start) / 10; frame > open/4 {
		t.Errorf("a frame over the open details takes %v, opening them %v: the text is laid out again each frame", frame, open)
	}
}

func TestHistoryDelete(t *testing.T) {
	a, _, tt := newTestApp(t)
	seedHistory(t, a)
	a.navigate("/history")
	click(t, tt, "明天上午十点的站会改到线上，链接我稍后发到群里。")
	chooseHistoryMenu(t, tt, "Delete")
	if !a.histUI.delAsk || !has(tt, "Delete this entry?") {
		t.Fatalf("no confirmation: %q", firstTexts(tt))
	}
	click(t, tt, "Cancel")
	if _, err := a.lib.store.History().Get(context.Background(), histCard); err != nil {
		t.Fatalf("Cancel deleted it: %v", err)
	}
	chooseHistoryMenu(t, tt, "Delete")
	if err := tt.Click("Delete"); err != nil {
		t.Fatal(err)
	}
	frames(tt)
	if _, err := a.lib.store.History().Get(context.Background(), histCard); !errors.Is(err, core.ErrNotFound) {
		t.Fatalf("still there: %v", err)
	}
	if a.histUI.sel != "" || len(a.hist.list) != 3 || has(tt, "明天上午十点的站会改到线上，链接我稍后发到群里。") {
		t.Errorf("after Delete: selected %q, %v", a.histUI.sel, historyIDs(a))
	}
}

func TestHistoryPageModelTimeZone(t *testing.T) {
	a, _, _ := newTestApp(t)
	instant := time.Date(2026, time.January, 2, 15, 4, 0, 0, time.UTC)
	a.hist.list = []store.Entry{{ID: "zone", Kind: store.KindTranscribe, Status: store.StatusDone, CreatedAt: instant.Add(-48 * time.Hour), Result: "old"}}
	a.hist.listFor = "transcribe\x00"
	a.histUI.sel = "zone"
	first := a.historyPageModel(instant)
	second := a.historyPageModel(instant.In(time.FixedZone("UTC+8", 8*60*60)))
	timeText := func(state historyViewState) string {
		for _, fact := range state.Detail.Facts {
			if fact.Label == "Time" {
				return fact.Value
			}
		}
		return ""
	}
	if first.Detail == nil || second.Detail == nil || timeText(first) == timeText(second) {
		t.Fatalf("timezone change kept stale detail time %q and %q", timeText(first), timeText(second))
	}
}

func TestHistoryChanged(t *testing.T) {
	a, _, tt := newTestApp(t)
	a.navigate("/history")
	frames(tt)
	put := func(id, result string) {
		e := store.Entry{ID: id, Kind: store.KindTranscribe, CreatedAt: time.Now(), Result: result, Delivery: "insert"}
		if err := a.lib.store.History().Put(context.Background(), e); err != nil {
			t.Fatal(err)
		}
	}
	// Shown: it reads again at once.
	put("01HISTNEW1", "A new result")
	a.historyChanged()
	if !has(tt, "A new result") {
		t.Fatalf("not refreshed while shown: %q", firstTexts(tt))
	}
	// Not shown: it reads again when it shows.
	a.navigate("/logs")
	frames(tt)
	put("01HISTNEW2", "Another result")
	a.historyChanged()
	if !a.hist.stale {
		t.Error("not marked stale")
	}
	a.navigate("/history")
	if !has(tt, "Another result") || a.hist.stale {
		t.Fatalf("not refreshed when shown: %q", firstTexts(tt))
	}
}

func historyIDs(a *app) []string {
	var ids []string
	for _, e := range a.hist.list {
		ids = append(ids, e.ID)
	}
	return ids
}

// chooseHistoryMenu chooses an item of the open details' menu.
func chooseHistoryMenu(t *testing.T, tt *ui.Tester, item string) {
	t.Helper()
	clickControl(t, tt, "More about this entry")
	if err := tt.ChooseMenuItem(item); err != nil {
		t.Fatal(err)
	}
	frames(tt)
}

// TestHistoryRecordingsFilterLooksPastTheNewest: "Only with recordings"
// finds a recording older than the entries the page reads at once.
func TestHistoryRecordingsFilterLooksPastTheNewest(t *testing.T) {
	a, _, tt := newTestApp(t)
	ctx, now := context.Background(), time.Now()
	put := func(id, audio string, at time.Time) {
		if err := a.lib.store.History().Put(ctx, store.Entry{ID: id, Kind: store.KindTranscribe, CreatedAt: at, Status: store.StatusDone, RawText: id, Result: id, Audio: audio}); err != nil {
			t.Fatal(err)
		}
	}
	put("old-recording", "old-recording.wav", now.Add(-24*time.Hour))
	for i := range historyLimit {
		put(fmt.Sprintf("plain-%03d", i), "", now.Add(-time.Duration(i)*time.Second))
	}
	a.navigate("/history")
	frames(tt)
	a.setHistoryFilter(false, true)
	frames(tt)
	if rows := a.historyPageModel(now).Rows; len(rows) != 1 || rows[0].ID != "old-recording" {
		t.Fatalf("with the filter on: %d rows, want the old recording", len(rows))
	}
	a.setHistoryFilter(false, false)
	frames(tt)
	if rows := a.historyPageModel(now).Rows; len(rows) != historyLimit {
		t.Fatalf("with the filter off: %d rows, want %d", len(rows), historyLimit)
	}
	// An entry opened from elsewhere shows also when the filter left it out.
	a.setHistoryFilter(false, true)
	frames(tt)
	a.openHistoryEntry(store.Entry{ID: "plain-000", Kind: store.KindTranscribe})
	frames(tt)
	if state := a.historyPageModel(now); state.Detail == nil || state.Detail.ID != "plain-000" {
		t.Fatal("the entry opened with the filter on does not show")
	}
}
