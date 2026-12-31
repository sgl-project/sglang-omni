package main

import (
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

func TestSelectedNavigationUsesAccent(t *testing.T) {
	a, _, tt := newTestApp(t)
	a.updateSettings(func(s *settings.Settings) {
		s.Appearance.Theme = settings.ThemeLight
		s.Appearance.Palette = "#b25280"
	})
	a.navigate("/transcribe")
	frames(tt)
	row, ok := tt.Find("Transcribe")
	if !ok {
		t.Fatalf("the selected navigation item is missing: %q", tt.Texts())
	}
	k := paletteTokens(a.prefs.Appearance.Palette, false)
	got := tt.Image().RGBAAt(int(row.X)-4, int(row.Y+row.H/2))
	if !colorNear(got, rgbaOf(k.Accent)) {
		t.Fatalf("selected navigation fill = %v, want the accent %v", got, k.Accent)
	}
}
