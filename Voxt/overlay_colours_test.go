package main

import (
	"testing"

	"github.com/egoist/mygo"
	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

// note (luojiaxuan): TestOverlayColours: the overlays are light by default, a white face with
// Voxt's blue marks over a light material, and Settings → Overlay style →
// Colours → Dark brings back the dark face over the dark material.
func TestOverlayColours(t *testing.T) {
	a, _, _ := newTestApp(t)
	a.ov.native = true
	a.updateSettings(func(s *settings.Settings) { s.Appearance.Palette = "#b25280" })
	native := &fakeBoxDropWindow{}
	previous := newBoxNativeWindow
	newBoxNativeWindow = func(mygo.WindowOptions) boxDropWindow { return native }
	t.Cleanup(func() { newBoxNativeWindow = previous })
	a.box = rewriteBox{open: true, shown: true, winShown: true}

	layout := a.currentSessionOverlayLayout()
	light := tok(overlayTheme(layout.Palette, layout.DarkFace))
	if layout.DarkFace || a.boxViewState().DarkFace {
		t.Fatal("the overlays should be light by default")
	}
	if light.OverlayFace != ui.RGB(250, 250, 252) || light.OverlayText != ui.RGB(29, 29, 31) || light.OverlayMark != light.Accent {
		t.Fatalf("light face %v, text %v, mark %v (accent %v)", light.OverlayFace, light.OverlayText, light.OverlayMark, light.Accent)
	}
	// note (luojiaxuan): the light face keeps Voxt's blue, not the user's colour.
	if blue := tok(overlayTheme("", false)).Accent; light.Accent != blue || light.Accent == paletteTokens("#b25280", false).Accent {
		t.Fatalf("light accent %v, Voxt's blue %v, the user's colour %v", light.Accent, blue, paletteTokens("#b25280", false).Accent)
	}
	a.boxSync()
	if !native.style.Light || native.style.Dark {
		t.Fatalf("light face over material %+v", native.style)
	}
	state := buildSettingsOverlayViewState(i18n.CurrentTranslator(), a.prefs.Overlay)
	if state.Colors != 0 || len(state.ColorsOptions) != 2 {
		t.Fatalf("settings colours %d of %q", state.Colors, state.ColorsOptions)
	}

	a.updateSettings(func(s *settings.Settings) { s.Overlay.Dark = true })
	layout = a.currentSessionOverlayLayout()
	dark := tok(overlayTheme(layout.Palette, layout.DarkFace))
	if !layout.DarkFace || !a.boxViewState().DarkFace {
		t.Fatal("Colours → Dark should reach the recording overlay and the Rewrite box")
	}
	if dark.OverlayFace != paletteTokens("#b25280", true).OverlayFace || dark.OverlayText != ui.RGB(245, 245, 247) || dark.OverlayMark != ui.RGB(255, 255, 255) {
		t.Fatalf("dark face %v, text %v, mark %v", dark.OverlayFace, dark.OverlayText, dark.OverlayMark)
	}
	a.boxSync()
	if !native.style.Dark || native.style.Light {
		t.Fatalf("dark face over material %+v", native.style)
	}
	form := overlayForm{colors: buildSettingsOverlayViewState(i18n.CurrentTranslator(), a.prefs.Overlay).Colors}
	if !form.overlay().Dark {
		t.Fatal("the settings form should keep Dark")
	}
}
