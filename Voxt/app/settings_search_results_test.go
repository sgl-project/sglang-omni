package main

import (
	"slices"
	"strings"
	"testing"

	"github.com/egoist/mygo/ui"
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

// TestGlobalResultShowsOneVisibleMatch: a result shows the one visible text
// with the match, never a tip, a search-only name or two fields run together.
func TestGlobalResultShowsOneVisibleMatch(t *testing.T) {
	row := func(c *ui.Context) {
		navRowMark(c, "row", "Dictionary", "Helps polishing", "Off", nil, func() {}, "Family name")
	}
	tip := func(c *ui.Context) { settingRowNoteTip(c, "row", "Hints", "Secret tip", "Shown note", func() {}) }
	library := func(c *ui.Context) {
		state := settingsStorageViewState{ModelPath: "~/models", ModelNote: "Shared by all apps"}
		modelFolderRows(c, state, nil, &settingsStorageLocalUI{}, func(string, string, string) {})
	}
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
		{"shared", "Model library", "Shared by all apps", library},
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
