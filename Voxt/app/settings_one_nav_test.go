package main

import (
	"slices"
	"strings"
	"testing"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/icons"
)

// TestNavIconSettingsRoot: /settings is a page, not an unknown settings
// section; its sections and the other top-level pages keep their own icons.
func TestNavIconSettingsRoot(t *testing.T) {
	if got := navIcon(settingsPath); got != icons.Settings {
		t.Errorf("navIcon(%q) = %v, want icons.Settings", settingsPath, got)
	}
	for _, section := range buildSettingsSections(i18n.NewTranslator("en")) {
		path := settingsPath + "/" + section.id
		if got, want := navIcon(path), settingsSectionIcon(section.id); got != want {
			t.Errorf("navIcon(%q) changed its section icon", path)
		}
	}
	for _, group := range navGroups {
		for _, page := range group.pages {
			if page.path == settingsPath {
				continue
			}
			if got := navIcon(page.path); got != page.icon {
				t.Errorf("navIcon(%q) no longer returns its page icon", page.path)
			}
		}
	}
}

// TestSettingsSectionsShareTheMainSidebar: Settings replaces the main
// sidebar's pages instead of adding a second navigation column.
func TestSettingsSectionsShareTheMainSidebar(t *testing.T) {
	for _, size := range []struct {
		name string
		w, h int
	}{{"default", windowWidth, windowHeight}, {"narrow", windowMinWidth, windowMinHeight}} {
		t.Run(size.name, func(t *testing.T) {
			a, _, tt := newTestApp(t)
			tt.SetSize(size.w, size.h)
			a.navigate(settingsPath)
			frames(tt)
			labels := tt.AccessLabels()
			for _, page := range []string{"Home", "History", "Notes", "Dictionary", "Snippets"} {
				if slices.Contains(labels, page) {
					t.Errorf("main sidebar page %q is still beside Settings: %q", page, labels)
				}
			}
			for _, section := range []string{"General", "Shortcuts", "Models", "About"} {
				if !slices.Contains(labels, section) {
					t.Errorf("settings section %q is not in the main sidebar: %q", section, labels)
				}
			}
			if !slices.Contains(labels, "Find in settings") {
				t.Errorf("settings search is gone: %q", labels)
			}
		})
	}
}

// TestSettingsGroupTitlesUseMainSidebarSections: titled settings groups go
// through the same SidebarSection renderer as the main sidebar's groups.
func TestSettingsGroupTitlesUseMainSidebarSections(t *testing.T) {
	a, _, _ := newTestApp(t)
	a.navigate(settingsPath)
	titled := 0
	for _, group := range a.navModel().Groups {
		if group.Title == "" {
			continue
		}
		titled++
		if group.ID == "" {
			t.Errorf("group %q has no section id, so the main sidebar does not render its title", group.Title)
		}
	}
	if titled != 4 {
		t.Fatalf("rendered %d titled settings groups, want 4", titled)
	}
}

// TestSettingsOpenHasSingleCurrentLocation: the selected section is the only
// current-location highlight; the footer does not repeat Settings.
func TestSettingsOpenHasSingleCurrentLocation(t *testing.T) {
	a, _, tt := newTestApp(t)
	a.navigate("/history")
	a.navigate(settingsPath)
	frames(tt)
	if slices.Contains(tt.AccessLabels(), "Settings") {
		t.Errorf("the open Settings dialog also has a footer row: %q", tt.AccessLabels())
	}
	state := a.navModel()
	selected := 0
	for _, group := range state.Groups {
		for _, page := range group.Pages {
			if page.Selected {
				selected++
			}
		}
	}
	if selected != 1 {
		t.Errorf("settings navigation selects %d sections, want 1", selected)
	}
}

// TestSettingsHasOnlySidebarBack: the sidebar Back row is the single way back
// from Settings, including when Settings was opened from another page.
func TestSettingsHasOnlySidebarBack(t *testing.T) {
	a, _, tt := newTestApp(t)
	a.navigate("/history")
	a.navigate("/settings/models")
	frames(tt)
	backRows := 0
	for _, label := range tt.AccessLabels() {
		if label == "Back" || strings.HasPrefix(label, "Back to ") {
			backRows++
		}
	}
	if backRows != 1 {
		t.Fatalf("settings has %d return controls, want only the sidebar Back row: %q", backRows, tt.AccessLabels())
	}
}

// TestSettingsBackReturnsToThePage: opening Settings from the sidebar keeps
// the way back in that same sidebar, including after the window is narrowed.
func TestSettingsBackReturnsToThePage(t *testing.T) {
	a, _, tt := newTestApp(t)
	a.navigate("/history")
	a.navigate(settingsPath)
	frames(tt)
	clickControl(t, tt, "Back")
	if a.settingsOpen || a.shownPath() != "/history" {
		t.Fatalf("Back returned to %q, settings open %v", a.shownPath(), a.settingsOpen)
	}
	tt.SetSize(windowMinWidth, windowMinHeight)
	a.navigate(settingsPath)
	frames(tt)
	if err := tt.ClickControl("Back"); err != nil {
		t.Fatalf("narrow Back: %v", err)
	}
	frames(tt)
	if a.settingsOpen || a.shownPath() != "/history" {
		t.Fatalf("narrow Back returned to %q, settings open %v", a.shownPath(), a.settingsOpen)
	}
}

// TestSettingsNavKeyboard: the shared sidebar keeps arrow-key selection.
func TestSettingsNavKeyboard(t *testing.T) {
	a, _, tt := newTestApp(t)
	a.navigate(settingsPath)
	frames(tt)
	clickControl(t, tt, "General")
	if got := a.shownPath(); got != "/settings/general" {
		t.Fatalf("General opened %q", got)
	}
	tt.Key(0, ui.KeyDown)
	tt.Key(0, ui.KeyEnter)
	frames(tt)
	if got := a.shownPath(); got != "/settings/shortcuts" {
		t.Fatalf("Down then Enter opened %q, want Shortcuts", got)
	}
}
