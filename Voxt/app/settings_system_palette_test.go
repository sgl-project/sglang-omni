package main

import (
	"testing"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

func TestAppearancePaletteUsesSystemColorPanel(t *testing.T) {
	previous := showSystemColorPanel
	t.Cleanup(func() { showSystemColorPanel = previous })

	var initial ui.Color
	var changed func(ui.Color)
	showSystemColorPanel = func(color ui.Color, change func(ui.Color)) bool {
		initial, changed = color, change
		return true
	}

	a, _, tt := newTestApp(t)
	a.navigate("/settings/appearance")
	frames(tt)
	row, ok := tt.Find("Accent colour")
	if !ok {
		t.Fatal("the Accent colour row is missing")
	}
	tt.ClickAt(row.X+row.W-12, row.Y+row.H/2)
	frames(tt)

	if changed == nil {
		t.Fatal("opening Accent colour did not open the system color panel")
	}
	if want := ui.Hex(settings.DefaultPalette); initial != want {
		t.Fatalf("system color panel started at %v, want the saved color %v", initial, want)
	}
	if hasExact(tt, "Hex") {
		t.Fatal("the custom-drawn picker is shown instead of the system color panel")
	}

	changed(ui.Hex("#b25280"))
	if got := a.prefs.Appearance.Palette; got != "#b25280" {
		t.Fatalf("system color panel changed the live palette to %q", got)
	}
	if got := a.settings.Get().Appearance.Palette; got != "#b25280" {
		t.Fatalf("system color panel saved the palette as %q", got)
	}
	if got := a.appearanceSettingsModel().Palette; got != "#b25280" {
		t.Fatalf("appearance settings kept palette %q", got)
	}
	if got := a.currentSessionOverlayLayout().Palette; got != "#b25280" {
		t.Fatalf("overlay kept palette %q", got)
	}
	if got := a.sgliveStyle().Accent; got == "" {
		t.Fatal("SGLive did not receive the custom accent")
	}
	if !hasExact(tt, "Custom") {
		t.Fatal("the system color panel change did not mark the palette Custom")
	}
}
