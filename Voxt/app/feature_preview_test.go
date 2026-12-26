package main

import (
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

// TestSettingsPreviews: the previews show what the settings are now.
func TestSettingsPreviews(t *testing.T) {
	a, _, tt := newTestApp(t)
	tt.SetSize(windowWidth, 2400)
	a.navigate("/settings/translate")
	a.updateSettings(func(s *settings.Settings) { s.Features.Translate.ShowCard = false })
	frames(tt)
	if !has(tt, "Typed where your cursor is") || has(tt, "Shown to you first. Nothing is inserted until you choose") {
		t.Errorf("typed: %q", tt.Texts())
	}
	a.updateSettings(func(s *settings.Settings) { s.Features.Translate.ShowCard = true }) // the settings file's
	frames(tt)
	if has(tt, "Typed where your cursor is") || !has(tt, "Shown to you first. Nothing is inserted until you choose") {
		t.Errorf("a card: %q", tt.Texts())
	}
	a.navigate("/settings/appearance")
	frames(tt)
	for _, preview := range []string{"Preview of the recording bar", "Preview of the window"} {
		if _, ok := tt.Find(preview); !ok {
			t.Errorf("no %q", preview)
		}
	}
	before := tt.Image()
	a.updateSettings(func(s *settings.Settings) { s.Overlay.Opacity = 0.6 })
	frames(tt)
	if same(before.Pix, tt.Image().Pix) {
		t.Error("the opacity does not show in the preview")
	}
}

func same(a, b []uint8) bool { return string(a) == string(b) }
