package main

import (
	"testing"

	"github.com/egoist/mygo"
	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/overlay/layout"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

// note (luojiaxuan): previewRecorder keeps the answer card's WebView requests.
type previewRecorder struct {
	*meetingDemoHost
	requests []sessionOverlayPreviewRequest
}

func (r *previewRecorder) overlayTranscriptResult(_ *uiContext, request sessionOverlayPreviewRequest) bool {
	r.requests = append(r.requests, request)
	return false
}

// note (luojiaxuan): TestOverlayPreviewFollowsFace: the formatted answer's WebView page takes
// the face's colour scheme, and on the light face an answer bubble's page is
// the bubble's white.
func TestOverlayPreviewFollowsFace(t *testing.T) {
	for _, dark := range []bool{false, true} {
		for _, fixture := range []string{"en/card-rewrite", "en/session-markdown-conversation"} {
			host, err := loadMeetingDemoHost("testdata/meeting")
			if err != nil {
				t.Fatal(err)
			}
			selectMeetingDemoFixture(t, host, fixture)
			if fixture == "en/card-rewrite" {
				host.sessionState.Card.Blocks[0].Text = "$x^2$"
			}
			host.sessionSeed.Overlay.Dark = dark
			recorder := &previewRecorder{meetingDemoHost: host}
			placement := host.sessionDemoPlacement()
			width := max(placement.width, layout.CardFillW(ovTestArea, 96)+2*layout.Pad)
			frames(ui.NewTester(func(context *ui.Context) {
				sessionOverlayView(context, &host.sessionState, host.sessionLayout, recorder, host.sessionLocal(),
					sessionOverlayAnimation{}, host.applySessionOverlayMeasurements, nil)
			}, width, placement.height))
			if len(recorder.requests) == 0 {
				t.Fatalf("%s dark=%v: no preview request", fixture, dark)
			}
			opaque := tok(overlayTheme(host.sessionLayout.Palette, dark)).OverlayOpaque
			bubbles := 0
			for _, request := range recorder.requests {
				if input := request.previewInput(); input.dark != dark {
					t.Fatalf("%s dark=%v: preview %q asks for dark=%v", fixture, dark, request.key, input.dark)
				}
				if request.blockIndex < 0 {
					continue
				}
				bubbles++
				if want := map[bool]ui.Color{false: ui.RGB(255, 255, 255), true: opaque}[dark]; request.background != want {
					t.Fatalf("%s dark=%v: bubble page %v, want %v", fixture, dark, request.background, want)
				}
			}
			if fixture == "en/session-markdown-conversation" && bubbles == 0 {
				t.Fatalf("dark=%v: the conversation's answers asked for no page", dark)
			}
		}
	}
}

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
	if state.Colors != 0 || len(state.ColorsOptions) != 3 {
		t.Fatalf("settings colours %d of %q", state.Colors, state.ColorsOptions)
	}

	// wall 181: As Appearance, the default, follows a dark theme, and the
	// system's when the theme follows the system.
	a.updateSettings(func(s *settings.Settings) { s.Appearance.Theme = settings.ThemeDark })
	if !a.currentSessionOverlayLayout().DarkFace || !a.boxViewState().DarkFace {
		t.Fatal("the overlays did not follow the dark Appearance theme")
	}
	a.updateSettings(func(s *settings.Settings) { s.Appearance.Theme = settings.ThemeSystem })
	if a.currentSessionOverlayLayout().DarkFace {
		t.Fatal("the overlays stayed dark after the theme went back to a light system")
	}
	a.systemDark = true
	a.resolveOverlayFace()
	if !a.currentSessionOverlayLayout().DarkFace {
		t.Fatal("the overlays did not follow the dark system")
	}
	a.systemDark = false
	a.resolveOverlayFace()

	a.updateSettings(func(s *settings.Settings) { s.Overlay.Face = settings.FaceDark })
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
	if form.overlay().Face != settings.FaceDark {
		t.Fatal("the settings form should keep Dark")
	}
}
