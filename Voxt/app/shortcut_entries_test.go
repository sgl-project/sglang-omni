package main

import (
	"slices"
	"testing"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/hotkey"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

// TestEveryShortcutFeatureHasBothSettingsEntries checks the two places a user
// can find a feature's shortcut: Settings → Shortcuts and the feature's page.
func TestEveryShortcutFeatureHasBothSettingsEntries(t *testing.T) {
	previous := sgliveShipped
	sgliveShipped = func() bool { return true }
	t.Cleanup(func() { sgliveShipped = previous })
	features := []string{
		hotkey.Transcribe, hotkey.Translate, hotkey.Rewrite,
		hotkey.Note, hotkey.Meeting, hotkey.Task, hotkey.SGLive, hotkey.SGLiveStop,
	}
	routes := map[string]string{
		hotkey.Transcribe: "/settings/transcribe",
		hotkey.Translate:  "/settings/translate",
		hotkey.Rewrite:    "/settings/rewrite",
		hotkey.Note:       "/notes",
		hotkey.Meeting:    "/settings/meetings",
		hotkey.Task:       tasksSettingsPath,
		hotkey.SGLive:     sglivePath,
		hotkey.SGLiveStop: sglivePath,
	}
	for _, feature := range features {
		t.Run(feature, func(t *testing.T) {
			a, _, tt := newTestApp(t)
			tt.SetSize(windowWidth, 2800)
			a.updateSettings(func(s *settings.Settings) {
				s.Features.TasksOn = true
				s.Features.SGLive.On = true
				s.Features.Task = settings.Hotkey{Keys: "Control+Option+J", Trigger: settings.TriggerTap}
				s.Features.Meeting.Hotkeys = []settings.Hotkey{{Keys: "Control+Option+M", Trigger: settings.TriggerTap}}
			})
			model := a.shortcutsSettingsModel()
			var central *settingsShortcutRowViewState
			for i := range model.Rows {
				row := &model.Rows[i]
				if row.Feature == feature {
					central = row
					break
				}
			}
			if central == nil {
				t.Fatalf("%s has no row in Settings → Shortcuts", feature)
			}
			if feature == hotkey.Task && central.Title != "Vocode" {
				t.Errorf("Vocode's central shortcut name = %q, want the sidebar name Vocode", central.Title)
			}
			a.navigate(routes[feature])
			frames(tt)
			want := central.Key.Label + " " + central.Key.Text
			if !slices.Contains(tt.AccessLabels(), want) {
				t.Errorf("%s page has no direct shortcut recorder %q: %q", feature, want, tt.AccessLabels())
			}
		})
	}
}

// TestFeatureShortcutEditUpdatesCentralShortcuts records on the feature page
// and reads the central page. Both must show the one saved value, with the
// one recorder's conflict check.
func TestFeatureShortcutEditUpdatesCentralShortcuts(t *testing.T) {
	a, tt := trTester(t)
	a.updateSettings(func(s *settings.Settings) {
		s.Features.Translate.Hotkeys = []settings.Hotkey{{Keys: "Control+Option+T", Trigger: settings.TriggerTap}}
	})
	frames(tt)
	clickControl(t, tt, "Transcribe Right ⌥")
	tt.Key(ui.Ctrl|ui.Alt, ui.KeyK)
	frames(tt)
	if got := a.settings.Get().Features.Transcribe.Hotkeys[0].Keys; got != "Control+Option+K" {
		t.Fatalf("saved %q", got)
	}
	for _, row := range a.shortcutsSettingsModel().Rows {
		if row.Feature == hotkey.Transcribe && row.KeyText != "⌃⌥K" {
			t.Fatalf("central row after the feature-page edit = %q, want ⌃⌥K", row.KeyText)
		}
	}
	a.navigate("/settings/shortcuts")
	frames(tt)
	if !hasExact(tt, "⌃⌥K") {
		t.Fatalf("central page does not show the feature-page edit: %q", tt.Texts())
	}
	clickControl(t, tt, "Transcribe ⌃⌥K")
	tt.Key(ui.Ctrl|ui.Alt, ui.KeyT)
	frames(tt)
	if !hasExact(tt, "Used by Translate") {
		t.Fatalf("central conflict check after the feature-page edit: %q", tt.Texts())
	}
}
