package main

import (
	"encoding/json"
	"reflect"
	"slices"
	"strings"
	"testing"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/core"
	"github.com/sgl-project/sglang-omni/Voxt/internal/learn"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

// sidebarInvariantItem is the part of a sidebar row that must not move.
type sidebarInvariantItem struct {
	Path, Title, Keys, Badge string
}

// sidebarInvariantGroup is one sidebar section's stable paths and order.
type sidebarInvariantGroup struct {
	ID, Title string
	Pages     []sidebarInvariantItem
}

// sidebarInvariantLayout is everything that changes the sidebar's rows or
// its width, excluding the current-location highlight.
type sidebarInvariantLayout struct {
	Groups                 []sidebarInvariantGroup
	Footer                 []sidebarInvariantItem
	NoticesCount           int
	NoticesLabel           string
	Rail, RailChosen       bool
	SidebarWidth, Min, Max float64
}

func sidebarInvariantLayoutOf(state *navViewState) sidebarInvariantLayout {
	layout := sidebarInvariantLayout{
		NoticesCount: state.NoticesCount, NoticesLabel: state.NoticesLabel,
		Rail: state.Rail, RailChosen: state.RailChosen,
		SidebarWidth: state.SidebarWidth, Min: state.MinSidebarWidth, Max: state.MaxSidebarWidth,
	}
	for _, group := range state.Groups {
		out := sidebarInvariantGroup{ID: group.ID, Title: group.Title}
		for _, page := range group.Pages {
			out.Pages = append(out.Pages, sidebarInvariantItem{Path: page.Path, Title: page.Title, Keys: page.Keys, Badge: page.Badge})
		}
		layout.Groups = append(layout.Groups, out)
	}
	for _, page := range state.Footer {
		layout.Footer = append(layout.Footer, sidebarInvariantItem{Path: page.Path, Title: page.Title, Keys: page.Keys, Badge: page.Badge})
	}
	return layout
}

func sidebarInvariantSelected(state *navViewState) []string {
	var selected []string
	for _, group := range state.Groups {
		for _, page := range group.Pages {
			if page.Selected {
				selected = append(selected, page.Path)
			}
		}
	}
	if state.SettingsSelected {
		selected = append(selected, settingsPath)
	}
	return selected
}

// featureTopLevelPath maps a Settings link for a relocated feature to its
// ordinary top-level page. Other Settings sections stay in Settings.
func featureTopLevelPath(path string) (string, bool) {
	id := path
	if rest, ok := strings.CutPrefix(path, "/settings/"); ok {
		id = "/" + rest
	}
	switch id {
	case "/transcribe", "/translate", "/rewrite":
		return id, true
	}
	return path, false
}

// TestSidebarNeverChangesAcrossPagesAndSettings is the regression contract
// for the one-level sidebar: only the selected row may depend on the page.
func TestSidebarNeverChangesAcrossPagesAndSettings(t *testing.T) {
	matrix := []struct {
		name  string
		size  [2]int
		setup func(*testing.T, *app, *ui.Tester)
	}{
		{name: "wide"},
		{name: "narrow", size: [2]int{windowMinWidth, windowMinHeight}},
		{name: "icon-rail", setup: func(t *testing.T, a *app, _ *ui.Tester) {
			a.updateSettings(func(s *settings.Settings) { s.Appearance.Rail, s.Appearance.RailChosen = true, true })
		}},
		{name: "hidden-features", setup: func(t *testing.T, a *app, _ *ui.Tester) {
			a.updateSettings(func(s *settings.Settings) { s.Features.Hidden = []string{"notes", "meetings"} })
		}},
		{name: "chinese", setup: func(t *testing.T, a *app, _ *ui.Tester) {
			a.updateSettings(func(s *settings.Settings) { s.General.Language = "zh-Hans" })
			a.applyLocale()
		}},
		{name: "badges-and-notices", setup: func(t *testing.T, a *app, _ *ui.Tester) {
			a.suggestions = append(a.suggestions, learn.Suggestion{Term: "Alpha"}, learn.Suggestion{Term: "Beta"})
			a.noticePosted(core.Notification{ID: "sidebar-invariant", Title: "Update ready"})
		}},
	}
	for _, tc := range matrix {
		t.Run(tc.name, func(t *testing.T) {
			a, _, tt := newTestApp(t)
			shipSGLive(t)
			a.updateSettings(func(s *settings.Settings) { s.Features.TasksOn, s.Features.SGLive.On = true, true })
			if tc.size != [2]int{} {
				tt.SetSize(tc.size[0], tc.size[1])
			}
			if tc.setup != nil {
				tc.setup(t, a, tt)
			}
			a.navigate("/home")
			frames(tt)
			want := sidebarInvariantLayoutOf(a.navModel())
			if len(want.Groups) == 0 {
				t.Fatal("the baseline sidebar has no groups")
			}

			paths := []string{}
			for _, page := range pages {
				if topLevel(page.path) && !a.pageHidden(page.path) {
					paths = append(paths, page.path)
				}
			}
			// These are top-level destinations even while movedPaths keeps
			// their old Settings links alive.
			for _, path := range []string{"/transcribe", "/translate", "/rewrite", "/meetings", tasksPath, sglivePath} {
				if !a.pageHidden(path) && !slices.Contains(paths, path) {
					paths = append(paths, path)
				}
			}
			paths = append(paths, settingsPath)
			for _, section := range settingsSections(a.prefs.Features) {
				paths = append(paths, settingsPath+"/"+section.id)
			}
			for _, path := range paths {
				t.Run(path, func(t *testing.T) {
					a.navigate(path)
					frames(tt)
					state := a.navModel()
					if got := sidebarInvariantLayoutOf(state); !reflect.DeepEqual(got, want) {
						gotJSON, _ := json.Marshal(got)
						wantJSON, _ := json.Marshal(want)
						t.Errorf("sidebar changed at %s:\n got: %s\nwant: %s", path, gotJSON, wantJSON)
					}
					wantSelected, feature := featureTopLevelPath(path)
					if !feature && (path == settingsPath || strings.HasPrefix(path, settingsPath+"/")) {
						wantSelected = settingsPath
					}
					selected := sidebarInvariantSelected(state)
					if len(selected) != 1 || selected[0] != wantSelected {
						t.Errorf("selection at %s = %v, want exactly [%s]", path, selected, wantSelected)
					}
				})
			}
		})
	}
}

// TestFeaturePagesDoNotUseSettingsChrome checks the ordinary page shell and
// that the old Settings feature links resolve to the same top-level page.
func TestFeaturePagesDoNotUseSettingsChrome(t *testing.T) {
	a, _, tt := newTestApp(t)
	shipSGLive(t)
	a.updateSettings(func(s *settings.Settings) { s.Features.TasksOn, s.Features.SGLive.On = true, true })
	for _, path := range []string{"/transcribe", "/translate", "/rewrite", "/meetings", tasksPath, sglivePath} {
		t.Run(path, func(t *testing.T) {
			a.navigate(path)
			frames(tt)
			if a.settingsOpen || a.shownPath() != path {
				t.Fatalf("feature page: settings open %v, path %q", a.settingsOpen, a.shownPath())
			}
			if _, back := a.headerBack(); back != nil {
				t.Fatalf("%s has a top-level Back button", path)
			}
			if tt.HasText("Find in settings") || tt.HasText("Close") {
				t.Fatalf("%s has Settings chrome: %q", path, tt.Texts())
			}
		})
	}
	for _, group := range settingsGroups() {
		for _, id := range group.ids {
			if slices.Contains([]string{"transcribe", "translate", "rewrite", "meetings"}, id) {
				t.Errorf("feature section %q is repeated in the Settings directory", id)
			}
		}
	}
}

// TestSettingsDirectoryAndFeatureDeepLinks covers the content-area directory,
// its in-page return action, and legacy links to feature sections.
func TestSettingsDirectoryAndFeatureDeepLinks(t *testing.T) {
	a, _, tt := newTestApp(t)
	shipSGLive(t)
	a.updateSettings(func(s *settings.Settings) { s.Features.TasksOn, s.Features.SGLive.On = true, true })
	a.navigate(settingsPath)
	frames(tt)
	if a.settingsOpen || a.shownPath() != settingsPath {
		t.Fatalf("directory: settings open %v, path %q", a.settingsOpen, a.shownPath())
	}
	if !tt.HasText("General") || !tt.HasText("ASR and LLM") {
		t.Fatalf("directory is missing grouped sections: %q", tt.Texts())
	}
	if tt.HasText("Find in settings") || tt.HasText("Close") {
		t.Fatalf("directory has a dialog close/search shell: %q", tt.Texts())
	}
	a.navigate("/settings/general")
	frames(tt)
	if !a.settingsOpen || a.shownPath() != "/settings/general" {
		t.Fatalf("section: settings open %v, path %q", a.settingsOpen, a.shownPath())
	}
	if !tt.HasText("Back to Settings") || !tt.HasText("Find in settings") {
		t.Fatalf("section does not have the Settings return/search chrome: %q", tt.Texts())
	}
	clickControl(t, tt, "Back to Settings")
	if a.settingsOpen || a.shownPath() != settingsPath {
		t.Fatalf("Back to Settings went to %q (open %v)", a.shownPath(), a.settingsOpen)
	}

	for link, want := range map[string]string{
		"transcribe":          "/transcribe",
		"settings/transcribe": "/transcribe",
		"lab-translate":       "/translate",
		"settings/tasks":      "/settings/tasks",
		"settings/sglive":     "/settings/sglive",
		"settings":            settingsPath,
	} {
		a.openURL("voxtnew://" + link)
		frames(tt)
		if got := a.shownPath(); got != want {
			t.Errorf("deep link %q opened %q, want %q", link, got, want)
		}
	}
}

// TestSGLiveOffStillHasSettingsEntry keeps SGLive discoverable when its
// primary sidebar item is off, without changing that sidebar.
func TestSGLiveOffStillHasSettingsEntry(t *testing.T) {
	testOffFeatureSettingsEntry(t, "SGLive", sglivePath, "Use SGLive", func(s *settings.Settings) { s.Features.SGLive.On = false }, func(f settings.Features) bool { return f.SGLive.On })
}

// TestVocodeOffStillHasSettingsEntry keeps Vocode discoverable and openable
// in Settings while its primary sidebar item is off.
func TestVocodeOffStillHasSettingsEntry(t *testing.T) {
	testOffFeatureSettingsEntry(t, "Vocode", tasksPath, "Use Vocode", func(s *settings.Settings) { s.Features.TasksOn = false }, func(f settings.Features) bool { return f.TasksOn })
}

func sidebarLayoutWithoutPath(layout sidebarInvariantLayout, path string) sidebarInvariantLayout {
	remove := func(page sidebarInvariantItem) bool { return page.Path == path }
	for i := range layout.Groups {
		layout.Groups[i].Pages = slices.DeleteFunc(layout.Groups[i].Pages, remove)
	}
	layout.Footer = slices.DeleteFunc(layout.Footer, remove)
	return layout
}

func testOffFeatureSettingsEntry(t *testing.T, title, featurePath, switchLabel string, disable func(*settings.Settings), isOn func(settings.Features) bool) {
	a, _, tt := newTestApp(t)
	shipSGLive(t)
	a.updateSettings(func(s *settings.Settings) { s.Features.TasksOn, s.Features.SGLive.On = true, true })
	a.navigate("/home")
	frames(tt)
	on := sidebarInvariantLayoutOf(a.navModel())

	a.updateSettings(disable)
	settingsEntry := settingsPath + "/" + strings.TrimPrefix(featurePath, "/")
	a.navigate(settingsPath)
	frames(tt)
	off := sidebarInvariantLayoutOf(a.navModel())
	if want := sidebarLayoutWithoutPath(on, featurePath); !reflect.DeepEqual(off, want) {
		t.Errorf("turning off %s changed more than its sidebar item:\n got: %+v\nwant: %+v", title, off, want)
	}
	if !tt.HasText(title) {
		t.Fatalf("%s is off and Settings has no entry: %q", title, tt.Texts())
	}
	clickControl(t, tt, title)
	frames(tt)
	if a.shownPath() != settingsEntry {
		t.Fatalf("the Settings %s entry opened %s, want %s", title, a.shownPath(), settingsEntry)
	}
	if got := sidebarInvariantLayoutOf(a.navModel()); !reflect.DeepEqual(got, off) {
		t.Errorf("opening Settings %s changed the primary sidebar:\n got: %+v\nwant: %+v", title, got, off)
	}
	if selected := sidebarInvariantSelected(a.navModel()); !slices.Equal(selected, []string{settingsPath}) {
		t.Errorf("selection at %s = %v, want only Settings", a.shownPath(), selected)
	}
	if title == "Vocode" && tt.HasText("Task folder") {
		t.Errorf("Vocode is off, but its configuration rows are still on the page: %q", tt.Texts())
	}

	// The page itself must be enough to turn the feature back on.
	clickControl(t, tt, switchLabel)
	frames(tt)
	if !isOn(a.prefs.Features) {
		t.Fatalf("%s is still off after using %q on its Settings page", title, switchLabel)
	}
	if a.pageHidden(featurePath) {
		t.Errorf("%s is on but its sidebar item is still hidden", title)
	}
}
