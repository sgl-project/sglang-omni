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

// TestSettingsSectionsShareTheMainSidebar: Settings' directory is in the
// content area; the main sidebar's pages stay beside it.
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
				if !slices.Contains(labels, page) {
					t.Errorf("main sidebar page %q is gone beside Settings: %q", page, labels)
				}
			}
			for _, section := range []string{"General", "Shortcuts", "Models", "About"} {
				if !slices.Contains(labels, section) {
					t.Errorf("settings section %q is not in the content directory: %q", section, labels)
				}
			}
		})
	}
}

// TestSettingsOpenHasSingleCurrentLocation: Settings is the one selected
// sidebar item, and its footer row remains visible.
func TestSettingsOpenHasSingleCurrentLocation(t *testing.T) {
	a, _, tt := newTestApp(t)
	a.navigate("/history")
	a.navigate(settingsPath)
	frames(tt)
	state := a.navModel()
	if !state.SettingsSelected {
		t.Fatal("Settings is not selected while its directory is open")
	}
	selected := sidebarInvariantSelected(state)
	if len(selected) != 1 || selected[0] != settingsPath {
		t.Errorf("selected sidebar items = %v, want exactly [%s]", selected, settingsPath)
	}
	if !slices.Contains(tt.AccessLabels(), "Settings") {
		t.Errorf("the selected Settings footer row is missing: %q", tt.AccessLabels())
	}
}

// TestSettingsHasOnlyDirectoryBack: a Settings section has one way back to
// the content-area directory.
func TestSettingsHasOnlyDirectoryBack(t *testing.T) {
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
	if backRows != 1 || !slices.Contains(tt.AccessLabels(), "Back to Settings") {
		t.Fatalf("settings has %d return controls, want only Back to Settings: %q", backRows, tt.AccessLabels())
	}
}

// TestSettingsBackReturnsToTheDirectory: section Back goes to the grouped
// directory in the content area, including at the narrow window size.
func TestSettingsBackReturnsToTheDirectory(t *testing.T) {
	a, _, tt := newTestApp(t)
	a.navigate("/history")
	a.navigate("/settings/models")
	frames(tt)
	clickControl(t, tt, "Back to Settings")
	if a.settingsOpen || a.shownPath() != settingsPath {
		t.Fatalf("Back returned to %q, settings open %v", a.shownPath(), a.settingsOpen)
	}
	tt.SetSize(windowMinWidth, windowMinHeight)
	a.navigate("/settings/models")
	frames(tt)
	clickControl(t, tt, "Back to Settings")
	if a.settingsOpen || a.shownPath() != settingsPath {
		t.Fatalf("narrow Back returned to %q, settings open %v", a.shownPath(), a.settingsOpen)
	}
}

// TestSettingsNavKeyboard: the content directory keeps arrow-key selection.
func TestSettingsNavKeyboard(t *testing.T) {
	a, _, tt := newTestApp(t)
	a.navigate(settingsPath)
	frames(tt)
	clickControl(t, tt, "General")
	if got := a.shownPath(); got != "/settings/general" {
		t.Fatalf("General opened %q", got)
	}
	a.navigate(settingsPath)
	frames(tt)
	tt.Key(0, ui.KeyDown)
	tt.Key(0, ui.KeyEnter)
	frames(tt)
	if got := a.shownPath(); got != "/settings/shortcuts" {
		t.Fatalf("Down then Enter opened %q, want Shortcuts", got)
	}
}

// Back keeps the directory's keyboard selection. Clicking that same item
// must open it again, even after a search navigated to another section.
func TestSettingsReopenSelectedSection(t *testing.T) {
	for _, name := range []string{"direct", "search", "clear"} {
		t.Run(name, func(t *testing.T) {
			a, _, tt := newTestApp(t)
			a.navigate(settingsPath)
			frames(tt)
			clickControl(t, tt, "Languages")
			if got := a.shownPath(); got != "/settings/languages" {
				t.Fatalf("Languages opened %q", got)
			}
			if name != "direct" {
				click(t, tt, "Find in settings")
				tt.Type("m")
				frames(tt)
				click(t, tt, "Speech models")
				if got := a.shownPath(); got != modelsPath {
					t.Fatalf("Speech models opened %q", got)
				}
				if name == "clear" {
					a.settingsForm.search = ""
					frames(tt)
				}
			}
			for range 2 {
				clickControl(t, tt, "Back to Settings")
				clickControl(t, tt, "Languages")
				if got := a.shownPath(); got != "/settings/languages" {
					t.Fatalf("clicking the selected Languages row after Back opened %q", got)
				}
			}
		})
	}
}
