package main

import (
	"slices"
	"strings"
	"testing"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/icons"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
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

// TestSettingsShowsSectionsBesideThePage: Settings has its sections in a
// column between the main sidebar's pages and the section shown.
func TestSettingsShowsSectionsBesideThePage(t *testing.T) {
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
					t.Errorf("settings section %q is not in the column: %q", section, labels)
				}
			}
			a.navigate("/settings/models")
			frames(tt)
			row, ok := tt.Find("Privacy")
			if !ok || row.W > sidebarWidth || float64(row.X+row.W) > float64(size.w)/2 {
				t.Errorf("the row of a section is %+v (found %v), want one inside the column", row, ok)
			}
			if !hasExact(tt, "Speech models") {
				t.Errorf("the section is not beside the column: %q", tt.Texts())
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
		t.Fatal("Settings is not selected while its page is open")
	}
	selected := sidebarInvariantSelected(state)
	if len(selected) != 1 || selected[0] != settingsPath {
		t.Errorf("selected sidebar items = %v, want exactly [%s]", selected, settingsPath)
	}
	if !slices.Contains(tt.AccessLabels(), "Settings") {
		t.Errorf("the selected Settings footer row is missing: %q", tt.AccessLabels())
	}
}

// TestSettingsHasNoWayBack: the column and the main sidebar are always
// there, so a section needs neither Back nor Close.
func TestSettingsHasNoWayBack(t *testing.T) {
	a, _, tt := newTestApp(t)
	a.navigate("/history")
	a.navigate("/settings/models")
	frames(tt)
	for _, label := range tt.AccessLabels() {
		if label == "Back" || label == "Close" || strings.HasPrefix(label, "Back to ") {
			t.Errorf("settings has %q", label)
		}
	}
	clickControl(t, tt, "History")
	if a.settingsOpen || a.shownPath() != "/history" {
		t.Fatalf("History opened %q, settings open %v", a.shownPath(), a.settingsOpen)
	}
}

// TestSettingsOpensTheLastSection: Settings opens General at first, and the
// section shown last after that.
func TestSettingsOpensTheLastSection(t *testing.T) {
	a, _, tt := newTestApp(t)
	clickControl(t, tt, "Settings")
	if got := a.shownPath(); got != "/settings/general" {
		t.Fatalf("Settings opened %q first, want General", got)
	}
	clickControl(t, tt, "Privacy")
	a.navigate("/history")
	frames(tt)
	clickControl(t, tt, "Settings")
	if got := a.shownPath(); got != "/settings/privacy" {
		t.Fatalf("Settings opened %q again, want Privacy", got)
	}
}

// TestSettingsModelCardsFitBesideTheColumns: the services' cards take two
// columns in the default window and one in the smallest, beside a full sidebar.
func TestSettingsModelCardsFitBesideTheColumns(t *testing.T) {
	for _, size := range []struct{ w, columns int }{{windowWidth, 2}, {windowMinWidth, 1}} {
		a, _, tt := newTestApp(t)
		a.updateSettings(func(s *settings.Settings) { s.Appearance.RailChosen = true })
		tt.SetSize(size.w, 3000)
		a.navigate(modelsPath)
		frames(tt)
		first, ok1 := tt.Find("Anthropic")
		second, ok2 := tt.Find("Google Gemini")
		third, ok3 := tt.Find("OpenAI")
		if !ok1 || !ok2 || !ok3 {
			t.Fatal("the services' cards are not on the page")
		}
		if two := first.X != second.X || second.X != third.X; two != (size.columns == 2) {
			t.Errorf("at %d the cards are at %v, %v and %v, want %d columns", size.w, first.X, second.X, third.X, size.columns)
		}
	}
}

// TestSettingsContentStaysByTheColumn: in a large window a section starts
// beside the column, and a feature's own page stays centered.
func TestSettingsContentStaysByTheColumn(t *testing.T) {
	a, _, tt := newTestApp(t)
	left := func(width int, path, text string) float32 {
		t.Helper()
		tt.SetSize(width, windowHeight)
		a.navigate(path)
		frames(tt)
		r, ok := tt.Find(text)
		if !ok {
			t.Fatalf("no %q at %s", text, path)
		}
		return r.X
	}
	if small, large := left(windowWidth, "/settings/general", "Open Voxt at login"), left(2200, "/settings/general", "Open Voxt at login"); small != large {
		t.Errorf("the section starts at %v in a large window, want %v", large, small)
	}
	if small, large := left(windowWidth, "/transcribe", "LLM polish"), left(2200, "/transcribe", "LLM polish"); large < small+400 {
		t.Errorf("Transcribe starts at %v in a large window and %v in the default one, want it centered", large, small)
	}
}

// TestSettingsNavKeepsTheSectionInView: in a small window the column scrolls
// to a section opened from elsewhere.
func TestSettingsNavKeepsTheSectionInView(t *testing.T) {
	a, _, tt := newTestApp(t)
	tt.SetSize(windowMinWidth, windowMinHeight)
	a.navigate("/settings/general")
	frames(tt)
	hidden, ok := tt.Find("Permissions")
	if ok && hidden.Y < windowMinHeight {
		t.Fatalf("Permissions is in view at %+v, so this test proves nothing", hidden)
	}
	a.navigate("/settings/permissions")
	frames(tt)
	if err := tt.ClickControl("History and storage"); err != nil || a.shownPath() != "/settings/storage" {
		t.Errorf("the column did not scroll to Permissions: %v, at %s", err, a.shownPath())
	}
}

// TestSettingsNavKeyboard: the arrows go on through the sections, whose
// pages do not take the focus from the column.
func TestSettingsNavKeyboard(t *testing.T) {
	a, _, tt := newTestApp(t)
	a.navigate("/settings/shortcuts")
	frames(tt)
	clickControl(t, tt, "General")
	for _, step := range []struct {
		key  ui.Key
		want string
	}{{ui.KeyDown, "/settings/shortcuts"}, {ui.KeyDown, "/settings/languages"}, {ui.KeyUp, "/settings/shortcuts"}} {
		tt.Key(0, step.key)
		frames(tt)
		if got := a.shownPath(); got != step.want {
			t.Fatalf("the arrow opened %q, want %s", got, step.want)
		}
	}
}
