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
// over black, so the native card uses the same black backdrop, with
// Transcribe's top highlight as without it.
func TestPureBlackNativeCardHasBlackBackdrop(t *testing.T) {
	for _, kind := range []store.Kind{store.KindTranslate, store.KindTranscribe} {
		a, _, _ := newTestApp(t)
		look := cardLook{name: "black", theme: settings.ThemeBlack, dark: true, black: true}
		look.set(a)
		snap(a, session.Snapshot{ID: "native-black", Kind: kind, State: session.Done,
			Card: true, Result: "The pure-black result."})
		tt := hudTester(a.overlayView, a.ov.w+2*layout.Pad, a.ov.h+2*layout.Pad)
		tt.SetVibrancy(true)
		frames(tt)

		img := tt.Image()
		// Below the 18-point highlight, left of the text.
		got := img.RGBAAt(layout.Pad+6, layout.Pad+a.ov.h/2)
		fill := voiceFaceFill(overlayThemeMode("", true, true), look.alpha())
		if want := cardLookPixel(fill.Over(ui.Hex("#000000"))); got != want {
			t.Errorf("%s: native pure-black card fill = %v, want the Settings preview's black-backed fill %v", kind, got, want)
		}
	}
}

// TestPureBlackNativeNoticeShowsHover: the black backdrop does not cover the
// hover state of a notice that can be clicked.
func TestPureBlackNativeNoticeShowsHover(t *testing.T) {
	theme := overlayThemeMode("", true, true)
	tt := ui.NewTester(func(c *ui.Context) {
		c.SetTheme(theme)
		button := voiceFace(c, ui.ButtonBase(c.Key("notice")), 10, .8).Label("notice")
		if button.Hovered() {
			button.Background(ui.Hex("#ff0000"))
		}
	}, 200, 100)
	tt.SetVibrancy(true)
	tt.Move(100, 50)
	frames(tt)
	if got := tt.Image().RGBAAt(100, 50); got.R != 255 || got.G != 0 {
		t.Errorf("hovered face = %v, want its hover fill", got)
	}
}
