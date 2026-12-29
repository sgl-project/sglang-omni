package main

import (
	"testing"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/overlay/layout"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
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

// TestPureBlackNativeCardHasBlackBackdrop: a native HUD's ordinary dark
// vibrancy must not show through a pure-black card. Settings previews the face
// over black, so the native result card uses the same black backdrop.
func TestPureBlackNativeCardHasBlackBackdrop(t *testing.T) {
	a, _, _ := newTestApp(t)
	look := cardLook{name: "black", theme: settings.ThemeBlack, dark: true, black: true}
	look.set(a)
	snap(a, session.Snapshot{ID: "native-black", Kind: store.KindTranslate, State: session.Done,
		Card: true, Result: "The pure-black translation result."})
	tt := hudTester(a.overlayView, a.ov.w+2*layout.Pad, a.ov.h+2*layout.Pad)
	tt.SetVibrancy(true)
	frames(tt)

	img := tt.Image()
	got := img.RGBAAt(img.Bounds().Dx()/2, layout.Pad+4)
	fill := voiceFaceFill(overlayThemeMode("", true, true), look.alpha())
	if want := cardLookPixel(fill.Over(ui.Hex("#000000"))); got != want {
		t.Errorf("native pure-black card fill = %v, want the Settings preview's black-backed fill %v", got, want)
	}
}
