package main

import (
	"testing"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

// TestOverlayUsesPureBlackForTheCard: the main window's pure black appearance
// reaches the recording card, while the ordinary dark face stays as before.
func TestOverlayUsesPureBlackForTheCard(t *testing.T) {
	a, _, _ := newTestApp(t)
	a.prefs.Appearance.Theme = settings.ThemeBlack
	model := a.currentSessionOverlayLayout()
	if !model.BlackFace {
		t.Fatal("pure black did not reach the overlay")
	}
	k := tok(overlayThemeMode(model.Palette, model.DarkFace, model.BlackFace))
	if k.Bg != ui.Hex("#000000") || k.Sidebar != ui.Hex("#000000") {
		t.Fatalf("pure black overlay background = %v, sidebar = %v", k.Bg, k.Sidebar)
	}
	a.prefs.Appearance.Theme = settings.ThemeDark
	model = a.currentSessionOverlayLayout()
	if model.BlackFace {
		t.Fatal("ordinary dark theme became pure black")
	}
	if got := tok(overlayThemeMode(model.Palette, model.DarkFace, model.BlackFace)); got.Bg == ui.Hex("#000000") {
		t.Fatal("ordinary dark face lost its existing background")
	}
}
