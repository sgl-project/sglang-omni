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
	for old, now := range map[string]string{
		"/transcribe":      "/settings/transcribe",
		"/translate":       "/settings/translate",
		"/rewrite":         "/settings/rewrite",
		"/app-enhancement": "/app-enhancement",
		"/settings/tasks":  labTasksPath,
		"/lab-tasks":       labTasksPath,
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
	a.navigate("/meetings")
	a.navigate("/app-enhancement")
	frames(tt)
	if !inLab(a.router.Path()) || !has(tt, "Back to Home") {
		t.Error("App rules is not in Lab")
	}
	clickControl(t, tt, "Back to Home")
	frames(tt)
	if got := a.shownPath(); got != "/home" {
		t.Errorf("leaving Lab opened %s, want /home", got)
	}
}

// TestSidebarItems: the sidebar has the features with a page, what
// every feature uses, and Lab and Settings; the features are in the last two.
func TestSidebarItems(t *testing.T) {
	a, _, tt := newTestApp(t)
	frames(tt)
	for _, name := range []string{"Home", "History", "Features", "Notes", "Meetings", "Tasks", "Across features", "Dictionary", "Snippets", "Settings", "Lab"} {
		if !hasExact(tt, name) {
			t.Errorf("no %s: %q", name, tt.Texts())
		}
	}
	a.navigate("/history")
	for _, name := range []string{"Transcribe", "Translate", "Ask", "App rules", "Logs"} {
		if r, ok := tt.Find(name); ok && r.X < 100 {
			t.Errorf("the sidebar has %s at %+v", name, r)
		}
	}
}

// TestSettingsAndLabLinks: a feature's settings lead to its instructions
// in Lab, and those back to its settings.
func TestSettingsAndLabLinks(t *testing.T) {
	a, _, tt := newTestApp(t)
	tt.SetSize(windowWidth, 2400)
	for _, page := range labFeaturePages {
		id := strings.TrimPrefix(page.path, "/lab-")
		if page.path == labTasksPath { // its settings are General's one row
			continue
		}
		a.navigate("/settings/" + id)
		link := "Instructions, dictionary and app rules"
		if id == "meetings" {
			link = "Change how summaries are written"
		}
		click(t, tt, link)
		if a.shownPath() != page.path {
			t.Fatalf("%s: went to %s", id, a.shownPath())
		}
		clickControl(t, tt, "Open Settings › "+pageTitle("/"+id))
		if a.shownPath() != "/settings/"+id {
			t.Fatalf("%s: back at %s", id, a.shownPath())
		}
	}
	// With Lab hidden, nothing leads there.
	a.updateSettings(func(s *settings.Settings) { s.Appearance.HideLab = true })
	if a.navigate("/settings/translate"); has(tt, "Instructions, dictionary and app rules") {
		t.Error("a link to the hidden Lab")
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
