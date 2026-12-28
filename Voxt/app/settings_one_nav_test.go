package main

import (
	"slices"
	"testing"

	"github.com/egoist/mygo/ui"
)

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
