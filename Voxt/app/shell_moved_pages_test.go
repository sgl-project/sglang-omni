package main

import (
	"slices"
	"strings"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
	"github.com/sgl-project/sglang-omni/Voxt/internal/hotkey"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

// TestMovedPages: links, notices and old settings that name a page of
// 2.x open where it is now, from any page.
func TestMovedPages(t *testing.T) {
	a, _, tt := newTestApp(t)
	a.updateSettings(func(s *settings.Settings) { s.Features.TasksOn = true })
	for old, now := range map[string]string{
		"/transcribe":      "/transcribe",
		"/translate":       "/translate",
		"/rewrite":         "/rewrite",
		"/app-enhancement": "/settings/app-enhancement",
		"/lab":             "/settings/how-it-works",
		"/lab-transcribe":  "/transcribe",
		"/lab-translate":   "/translate",
		"/lab-rewrite":     "/rewrite",
		"/lab-meetings":    "/settings/meetings",
		"/lab-tasks":       "/settings/tasks",
		"/lab-experiments": "/settings/experiments",
	} {
		for _, open := range []func(){
			func() { a.navigate(old) },
			func() { a.openURL("voxtnew:/" + old) },
		} {
			a.navigate("/home")
			open()
			frames(tt)
			if a.shownPath() != now {
				t.Errorf("%s opens %s, want %s", old, a.shownPath(), now)
			}
		}
	}
}

// TestSidebarItems: the sidebar has the feature pages, what every feature
// uses, and Settings.
func TestSidebarItems(t *testing.T) {
	original := searchPanelPath
	t.Cleanup(func() { searchPanelPath = original })
	searchPanelPath = ""
	unavailable, _, view := newTestApp(t)
	frames(view)
	if hasExact(view, "Voice Search") || sidebarOptional(voiceSearchPath) {
		t.Fatal("missing companion exposed in sidebar")
	}
	for _, cmd := range unavailable.commands() {
		if cmd.id == "go"+voiceSearchPath {
			t.Fatal("missing companion exposed in palette")
		}
	}
	searchPanelPath = "mock-panel"
	a, _, tt := newTestApp(t)
	frames(tt)
	for _, name := range []string{"Home", "History", "Features", "Notes", "Transcribe", "Voice Search", "Translate", "Rewrite", "Meetings", "Vocode", "Across features", "Dictionary", "Snippets", "Settings"} {
		if !hasExact(tt, name) {
			t.Errorf("no %s: %q", name, tt.Texts())
		}
	}
	a.web = &searchBridge{out: make(chan any, 8)}
	before := a.shownPath()
	for range 2 {
		if err := tt.Click("Voice Search"); err != nil {
			t.Fatal(err)
		}
		frames(tt)
		if a.shownPath() != before || a.nav == voiceSearchPath || len(a.web.out) != 2 {
			t.Fatal("panel did not open over the current page")
		}
		<-a.web.out
		if (<-a.web.out).(searchReply).Op != "open" {
			t.Fatal("expected open")
		}
	}
	a.web = nil
	a.navigate("/history")
	for _, name := range []string{"App rules", "Lab", "Logs"} {
		if r, ok := tt.Find(name); ok && r.X < 100 {
			t.Errorf("the sidebar has %s at %+v", name, r)
		}
	}
}

// TestSettingsHoldLab: what Lab had is in the feature pages and the
// non-feature Settings sections.
func TestSettingsHoldLab(t *testing.T) {
	a, _, tt := newTestApp(t)
	a.updateSettings(func(s *settings.Settings) { s.Features.TasksOn = true })
	tt.SetSize(windowWidth, 3000)
	for section, names := range map[string][]string{
		"transcribe":      {"LLM polish", "When it polishes", "Let speech recognition use your dictionary terms", "Instructions", "Show the full text", "Test", "Then press a key"},
		"translate":       {"Translate into", "Let speech recognition use your dictionary terms", "Instructions", "Show the full text", "Test", "Then press a key"},
		"rewrite":         {"Let speech recognition use your dictionary terms", "Instructions", "Show the full text", "Test", "Then press a key"},
		"meetings":        {"Offer to record", "Let speech recognition use your dictionary terms", "Correction", "Summary", "Show the full text", "Test"},
		"tasks":           {"Task folder", "Task permissions", "Ask before changes", "Let speech recognition use your dictionary terms"},
		"how-it-works":    {"Every feature also reads", "Everything is on Voxt’s defaults"},
		"app-enhancement": {"No app rules yet", "Browsers for website rules"},
		"experiments":     {"Sessions", "Tell us how they work for you"},
	} {
		a.navigate("/settings/" + section)
		frames(tt)
		for _, name := range names {
			if !hasExact(tt, name) {
				t.Errorf("%s: no %q in %q", section, name, tt.Texts())
			}
		}
	}

}

// TestOldHiddenFeatures: ids of features that lost their page are ignored.
func TestOldHiddenFeatures(t *testing.T) {
	a, _, tt := newTestApp(t)
	a.updateSettings(func(s *settings.Settings) {
		s.Features.Hidden = []string{settings.HideTranslate, settings.HideRewrite, settings.HideAppEnhancement, settings.HideMeetings}
	})
	a.navigate("/history")
	if hasExact(tt, "Meetings") || !hasExact(tt, "Notes") {
		t.Errorf("the hidden Meetings: %q", tt.Texts())
	}
	if !slices.ContainsFunc(a.hotkeyPlan().Bindings, func(b proto.HotkeyBinding) bool { return strings.HasPrefix(b.ID, hotkey.Translate+"/") }) {
		t.Error("Translate has no shortcut")
	}
}

// TestLabHasNoPagesLeft: ⌘K and the sheet of shortcuts name the sections,
// not Lab, and Tasks' section stays to reopen the feature.
func TestLabHasNoPagesLeft(t *testing.T) {
	a, _, tt := newTestApp(t)
	frames(tt)
	ids := map[string]bool{}
	for _, cmd := range a.commandList() {
		if cmd.title == "Lab" || cmd.group == "Lab" {
			t.Errorf("a command of Lab: %q in %q", cmd.title, cmd.group)
		}
		ids[cmd.title] = true
	}
	for _, name := range []string{"How it works", "App rules", "Experiments"} {
		if !ids[name] {
			t.Errorf("no command %q", name)
		}
	}
	has := func(features settings.Features) bool {
		return slices.ContainsFunc(settingsSections(features), func(s settingsSectionCatalogEntry) bool { return s.id == labTasks })
	}
	if !has(a.prefs.Features) || !has(settings.Features{}) || !has(settings.Features{Hidden: []string{labTasks}}) {
		t.Error("Tasks' section does not stay available to reopen the feature")
	}
}
