package main

import (
	"context"
	"image/png"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/activity"
	"github.com/sgl-project/sglang-omni/Voxt/internal/learn"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/snippet"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// TestWindowPreview writes the main window's pages to VOXTNEW_WINDOW_SHOTS: filled, dark in Chinese, narrow, and new. VOXTNEW_WINDOW_PAGES, comma separated, limits the pages.
func TestWindowPreview(t *testing.T) {
	dir := os.Getenv("VOXTNEW_WINDOW_SHOTS")
	if dir == "" {
		t.Skip("set VOXTNEW_WINDOW_SHOTS to a folder")
	}
	pages := []string{"/home", "/history", "/transcribe", "/translate", "/rewrite", "/notes", "/meetings", "/meetings#m-0", "/meetings#m-1", "/tasks", "/dictionary", "/snippets", "/lab", "/lab-transcribe", "/lab-rewrite", "/lab-meetings", "/app-enhancement"}
	for _, section := range settingsSections(settings.Features{}) {
		pages = append(pages, "/settings/"+section.id)
	}
	if only := os.Getenv("VOXTNEW_WINDOW_PAGES"); only != "" {
		pages = strings.Split(only, ",")
	}
	shoot := func(a *app, tt *ui.Tester, scene string) {
		for _, path := range pages {
			page, detail, _ := strings.Cut(path, "#")
			a.closeMeetingDetail()
			a.navigate(page)
			if detail != "" {
				a.openMeetingDetail(detail)
			}
			for range 20 {
				frames(tt)
				<-time.After(10 * time.Millisecond) // the icons and sizes load beside the window
			}
			tt.Advance(time.Second)
			frames(tt)
			f, err := os.Create(filepath.Join(dir, scene+strings.NewReplacer("/", "-", "#", "-").Replace(path)+".png"))
			if err != nil {
				t.Fatal(err)
			}
			if err = png.Encode(f, tt.Image()); err != nil {
				t.Fatal(err)
			}
			_ = f.Close()
		}
	}
	scenes := strings.Split(os.Getenv("VOXTNEW_WINDOW_SCENES"), ",")
	wants := func(scene string) bool { return scenes[0] == "" || slices.Contains(scenes, scene) }

	a, _, tt := newTestApp(t)
	tt.SetSize(1220, 776)
	readyModels(a)
	allowAll(a)
	seedPreview(t, a)
	if wants("en") {
		setSnapshotMode(a, tt, false)
		shoot(a, tt, "en")
	}
	if wants("narrow") {
		tt.SetSize(windowMinWidth, windowMinHeight)
		shoot(a, tt, "narrow")
		tt.SetSize(1220, 776)
	}
	if wants("zh") {
		a.updateSettings(func(s *settings.Settings) {
			s.General.Language, s.General.MainLanguage, s.General.OtherLanguages = "zh-Hans", "zh", []string{"en", "ja"}
		})
		setSnapshotMode(a, tt, true)
		shoot(a, tt, "zh")
		a.updateSettings(func(s *settings.Settings) { s.General.Language = "en" })
	}
	if wants("new") {
		b, _, bt := newTestApp(t)
		bt.SetSize(1220, 776)
		shoot(b, bt, "new")
	}
}

func seedPreview(t *testing.T, a *app) {
	t.Helper()
	ctx, now := context.Background(), time.Now()
	a.setRules(sampleRules())
	a.updateSettings(func(s *settings.Settings) {
		s.Features.Transcribe.SetCleanWhen(settings.CleanAtStop)
		s.Features.Transcribe.Structure = true
		s.Dictionary.SpeechContext = "Product design meetings. Names: Pat, Jessie, Kimi"
	})
	put := func(err error) {
		t.Helper()
		if err != nil {
			t.Fatal(err)
		}
	}
	for i, e := range []store.Entry{
		{Kind: store.KindTranscribe, AppName: "Slack", RawText: "um the design review on tuesday is moved to thursday 3 pm", Result: "The design review on Tuesday is moved to Thursday, 3 pm.", CreatedAt: now.Add(-2 * time.Minute)},
		{Kind: store.KindTranslate, AppName: "Mail", TargetLang: "en", RawText: "明天下午三点开会", Result: "The meeting is at 3 pm tomorrow.", CreatedAt: now.Add(-50 * time.Minute)},
		{Kind: store.KindTranscribe, AppName: "Mail", RawText: "thanks I will send the notes friday", Result: "thanks I will send the notes friday", Error: "ollama: connection refused", CreatedAt: now.Add(-3 * time.Hour)},
		{Kind: store.KindRewrite, AppName: "Notes", PromptText: "make this shorter", SourceText: "We would like to kindly ask you to send us the file.", Result: "Please send us the file.", CreatedAt: now.Add(-26 * time.Hour)},
		{Kind: store.KindTranscribe, AppName: "Terminal", Status: store.StatusFailed, Error: "No speech was found", CreatedAt: now.Add(-30 * time.Hour)},
	} {
		e.ID = "preview-" + string(rune('a'+i))
		if e.Status == "" {
			e.Status = store.StatusDone
		}
		e.ASRProvider, e.LLMProvider, e.AudioMS, e.ASRMS, e.LLMMS, e.TotalMS = fakeASRModel.ID, fakeLLMModel.ID, 5200, 310, 800, 1300
		put(a.lib.store.History().Put(ctx, e))
	}
	for i, text := range []string{"Start the download first, then do permissions while it runs.", "Ask Mei about the invoice before Friday.", "The onboarding video needs captions, and the second scene is too long for people who only want to know which key to press."} {
		put(a.lib.store.Notes().Put(ctx, store.Note{ID: "preview-" + text[:3], Text: text, AppName: []string{"Slack", "Mail", ""}[i], CreatedAt: now.Add(-time.Duration(i*9+1) * time.Hour)}))
	}
	for _, term := range []store.Term{
		{Term: "Kubernetes", Aliases: []string{"cooper netties"}, Enabled: true}, {Term: "VoxtNew", Aliases: []string{"vox new", "box to new"}, Enabled: true},
		{Term: "Mei Lindqvist", Aliases: []string{"may lind quest"}, Note: "Design", Enabled: true}, {Term: "豆包", Enabled: false},
	} {
		term.ID = term.Term
		put(a.lib.store.Dictionary().Put(ctx, term))
	}
	data, err := snippet.List{Snippets: []snippet.Snippet{
		{ID: "a", Trigger: "my address", Text: "12 Rue de la Paix, 75002 Paris, France"}, {ID: "b", Trigger: "book a call", Text: "You can pick a time here: https://cal.example.com/thirty-minutes"},
	}}.Marshal()
	put(err)
	put(a.lib.store.Documents().Put(ctx, snippet.Key, data))
	seedSnapshotMeetings(t, a)
	if _, err := learn.NewBook(a.lib.store.Documents(), a.lib.store.Dictionary()).Propose(ctx, twoSuggestions); err != nil {
		t.Fatal(err)
	}
	var log activity.Log
	for back := range 90 {
		if back%7 != 3 && back%5 != 4 {
			for range back%4 + 1 {
				log.Add(now.AddDate(0, 0, -back), activity.Result{Chars: 240, Spoken: 230, Audio: 70 * time.Second})
			}
		}
	}
	data, err = log.Marshal()
	put(err)
	put(a.lib.store.Documents().Put(ctx, activity.Key, data))
	a.act = homeActivity{}
	a.loadSuggestions()
	a.historyChanged()
}
