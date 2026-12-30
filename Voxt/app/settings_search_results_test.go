package main

import (
	"fmt"
	"slices"
	"strings"
	"testing"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
)

// TestFeaturePageShowsNoSettingsSearchResults: a search left in Settings adds
// no result rows to a feature's own page, which has no search bar.
func TestFeaturePageShowsNoSettingsSearchResults(t *testing.T) {
	a, _, tt := newTestApp(t)
	for _, path := range []string{"/transcribe", "/translate", "/rewrite"} {
		a.settingsForm.search = ""
		a.navigate(path)
		frames(tt)
		want := tt.Texts()
		a.navigate("/settings/general")
		a.settingsForm.search = "microphone"
		frames(tt)
		a.navigate(path)
		frames(tt)
		if a.settingsForm.search == "" {
			t.Fatal("the search did not stay in Settings, so this proves nothing")
		}
		if got := tt.Texts(); !slices.Equal(got, want) {
			t.Errorf("%s changed after a Settings search:\n got %q\nwant %q", path, got, want)
		}
	}
}

// Both storage rows contain the data path in this fixture. Click the
// second result, then check that Return wraps around to the first.
func TestSettingsSearchClicksSecondStorageResult(t *testing.T) {
	for _, locale := range []string{"en", "zh-Hans"} {
		t.Run(locale, func(t *testing.T) {
			a, _, tt := newTestApp(t)
			i18n.SetLocale(locale)
			a.navigate("/settings/general")
			click(t, tt, i18n.T("Find in settings"))
			query := a.storageSettingsModel().DataPath
			tt.Type(query)
			frames(tt)
			first, ok1 := tt.Find(i18n.T("Data folder"))
			second, ok2 := tt.Find(i18n.T("Model library"))
			if query == "" || !ok1 || !ok2 || first.Y >= second.Y || !hasExact(tt, i18n.N(2, "%d match", "%d matches", 2)) {
				t.Fatal("expected two ordered storage results")
			}
			click(t, tt, i18n.T("Model library"))
			if a.shownPath() != "/settings/storage" || a.settingsForm.search != query {
				t.Fatalf("expected Storage with the same query, got %q", a.shownPath())
			}
			if !hasExact(tt, i18n.T("%d of %d", 2, 2)) {
				t.Fatalf("clicked Model library, got match %d of %d", a.settingsForm.find.cur, a.settingsForm.findN)
			}
			click(t, tt, i18n.T("Find in settings"))
			tt.Key(0, ui.KeyEnter)
			if !hasExact(tt, i18n.T("%d of %d", 1, 2)) {
				t.Error("Return did not wrap to Data folder")
			}
		})
	}
}

// TestGlobalResultShowsOneVisibleMatch: a result shows the one visible text
// with the match, never a tip, a search-only name or two fields run together.
func TestGlobalResultShowsOneVisibleMatch(t *testing.T) {
	row := func(c *ui.Context) {
		navRowMark(c, "row", "Dictionary", "Helps polishing", "Off", nil, func() {}, "Family name")
	}
	tip := func(c *ui.Context) { settingRowNoteTip(c, "row", "Hints", "Secret tip", "Shown note", func() {}) }
	for _, test := range []struct {
		query, title, text string
		build              func(*ui.Context)
	}{
		{"polishing", "Dictionary", "Helps polishing", row},
		{"off", "Dictionary", "Off", row},
		{"polishing off", "Dictionary", "", row},
		{"family", "Dictionary", "", row},
		{"secret", "Hints", "", tip},
		{"shown", "Hints", "Shown note", tip},
	} {
		settingsSearchQuery, settingsSearchIndexing, settingsSearchIndexResults = test.query, true, nil
		ui.NewTester(func(c *ui.Context) {
			settingsSearchIndexResults = nil
			test.build(c)
		}, 400, 200)
		got := settingsSearchIndexResults
		settingsSearchQuery, settingsSearchIndexing, settingsSearchIndexResults = "", false, nil
		if want := (settingsSearchResult{title: test.title, text: test.text}); len(got) != 1 || got[0] != want {
			t.Errorf("%s: results = %+v, want %+v", strings.ToUpper(test.query), got, want)
		}
	}
}

// A group in global search represents its heading. Opening the group must
// reveal its first control and keep the count stable for the same query.
func TestSettingsSearchOpensSpeechModels(t *testing.T) {
	for _, size := range [][2]int{{1107, 735}, {800, 530}} {
		t.Run(fmt.Sprintf("%dx%d", size[0], size[1]), func(t *testing.T) {
			a, _, tt := newTestApp(t)
			tt.SetSize(size[0], size[1])
			a.navigate("/settings/languages")
			click(t, tt, "Find in settings")
			tt.Type("m")
			frames(tt)
			before := a.settingsForm.findN
			if before < 2 {
				t.Fatal("expected at least two matches")
			}
			click(t, tt, "Speech models")
			if a.shownPath() != modelsPath {
				t.Fatalf("opened %q", a.shownPath())
			}
			if n := a.settingsForm.findN; n != before {
				t.Errorf("same query has %d matches before navigation and %d after", before, n)
			}
			if !hasExact(tt, fmt.Sprintf("2 of %d", before)) {
				t.Errorf("wrong selected match, got %d", a.settingsForm.find.cur)
			}
			title, ok := tt.Find("Speech models")
			if !ok || title.Y < titleBarHeight || title.Y+title.H+rowH > float32(size[1]) {
				t.Errorf("opening the heading left the first row below the viewport: %+v", title)
			}
			row, ok := tt.Find("Qwen3-ASR 0.6B (4bit)")
			if !ok || row.Y < title.Y+title.H || row.Y+row.H > float32(size[1]) {
				t.Errorf("opening Speech models did not reveal its controls: %+v", row)
			}
		})
	}
}

func TestSettingsFindStableAcrossSections(t *testing.T) {
	a, _, tt := newTestApp(t)
	for _, q := range []string{"e", "m", "o", "LLM", "audio", "voice", "settings", "models", "app", "model"} {
		count := -1
		for _, id := range []string{"languages", "models", "general", "privacy", "audio", "storage", "app-enhancement"} {
			a.navigate("/settings/" + id)
			a.settingsForm.search = q
			frames(tt)
			n := a.settingsForm.findN
			if count < 0 {
				count = n
			}
			if n == 0 || n != count {
				t.Errorf("%q has %d matches on %s, want %d", q, n, id, count)
			}
		}
	}
}
