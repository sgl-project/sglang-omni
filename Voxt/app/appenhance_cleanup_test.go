package main

import (
	"testing"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/appctx"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

func TestAppEnhancementTranscribeCleanup(t *testing.T) {
	for _, lang := range []string{"en", "zh-Hans"} {
		t.Run(lang, func(t *testing.T) {
			dir := testDir(t)
			a, _, tt := newTestAppIn(t, dir)
			tt.SetSize(windowWidth, 1600)
			a.setRules(sampleRules())
			a.updateSettings(func(s *settings.Settings) { s.General.Language = lang })
			a.aeUI.sel, a.aeUI.editing = "g-chat", true
			a.navigate("/app-enhancement")
			frames(tt)
			global := a.settings.Get().Features.Transcribe.Enhance
			defaultLabel := i18n.T("Same as Transcribe")
			stored := func(id string) appctx.Group {
				if a.aeDraft != nil && a.aeDraft.group.ID == id {
					return a.aeDraft.group
				}
				g, _ := storedRules(t, a).Group(id)
				return g
			}
			if !hasExact(tt, defaultLabel) {
				t.Fatalf("existing group does not follow the global setting: %q", tt.Texts())
			}
			choose := func(index int, want appctx.Cleanup) {
				t.Helper()
				clickControl(t, tt, i18n.T("AI polish in these apps"))
				for _, option := range []string{defaultLabel, i18n.T("Always"), i18n.T("Never")} {
					if !hasExact(tt, option) {
						t.Fatalf("missing clean-up choice %q: %q", option, tt.Texts())
					}
				}
				tt.Key(0, ui.KeyHome)
				for range index {
					tt.Key(0, ui.KeyDown)
				}
				tt.Key(0, ui.KeyEnter)
				frames(tt)
				if g := stored("g-chat"); g.TranscribeCleanup != want {
					t.Fatalf("saved clean-up = %q, want %q", g.TranscribeCleanup, want)
				}
				if a.settings.Get().Features.Transcribe.Enhance != global {
					t.Fatal("group override changed global clean-up")
				}
				if g := stored("g-code"); g.TranscribeCleanup != appctx.CleanupDefault {
					t.Fatal("group override changed another group")
				}
			}
			choose(1, appctx.CleanupOn)
			choose(2, appctx.CleanupOff)
			choose(0, appctx.CleanupDefault)
			choose(2, appctx.CleanupOff)

			// Removing Transcribe hides its override without erasing it.
			useFor(t, tt, i18n.T("Transcribe"))
			if hasExact(tt, i18n.T("AI polish in these apps")) {
				t.Fatal("clean-up shown for a group that excludes Transcribe")
			}
			if g := stored("g-chat"); g.Features.Transcribe || g.TranscribeCleanup != appctx.CleanupOff {
				t.Fatalf("hidden override not retained: %+v", g)
			}
			a.saveAppEnhancementGroup()
			a.aeUI.sel, a.aeUI.editing = "g-code", true
			frames(tt)
			if !hasExact(tt, defaultLabel) {
				t.Fatal("another group inherited the previous group's selection")
			}
			a.aeUI.editing = false
			frames(tt)
			a.aeUI.sel, a.aeUI.editing = "g-chat", true
			frames(tt)
			useFor(t, tt, i18n.T("Transcribe"))
			if !hasExact(tt, i18n.T("Never")) {
				t.Fatal("re-enabled Transcribe did not restore its clean-up choice")
			}

			a.saveAppEnhancementGroup()
			// A new app instance reads the choice from the saved rules document.
			b, _, bt := newTestAppIn(t, dir)
			bt.SetSize(windowWidth, 1600)
			b.aeUI.sel, b.aeUI.editing = "g-chat", true
			b.navigate("/app-enhancement")
			if g, _ := b.aeRules.Group("g-chat"); g.TranscribeCleanup != appctx.CleanupOff || !g.Features.Transcribe {
				t.Fatalf("reloaded group: %+v", g)
			}
			if !hasExact(bt, i18n.T("Never")) {
				t.Fatal("reloaded choice is not shown")
			}
		})
	}
}

// useFor turns the rule in the sheet on or off for a feature.
func useFor(t *testing.T, tt *ui.Tester, feature string) {
	t.Helper()
	clickControl(t, tt, i18n.T("Use for"))
	if err := tt.ChooseMenuItem(feature); err != nil {
		t.Fatal(err)
	}
	frames(tt)
}
