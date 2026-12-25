package main

import (
	"fmt"
	"image"
	"testing"
	"time"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

// TestTransparentSidebarFade covers the solid band left at the bottom of
// either navigation layout when the window background is transparent.
func TestTransparentSidebarFade(t *testing.T) {
	for _, rail := range []bool{false, true} {
		for _, dark := range []bool{false, true} {
			t.Run(fmt.Sprintf("rail=%t/dark=%t", rail, dark), func(t *testing.T) {
				a, _, tt := newTestApp(t)
				tt.SetSize(windowWidth, windowMinHeight)
				tt.SetDark(dark)
				a.updateSettings(func(s *settings.Settings) {
					s.Appearance.Theme = settings.ThemeTransparent
					s.Appearance.WindowTransparency = settings.MaxWindowTransparency
					s.Appearance.Rail, s.Appearance.RailChosen = rail, true
				})
				frames(tt)
				img := tt.Image()
				x, y := 4, img.Bounds().Dy()-1
				if !rail {
					bounds, ok := tt.Find("Sections")
					if !ok {
						t.Fatal("sidebar is missing")
					}
					x, y = int(bounds.X)+1, int(bounds.Y+bounds.H)-1
				}
				background := paletteTokens(a.prefs.Appearance.Palette, dark).Sidebar.
					Alpha(1 - float32(settings.MaxWindowTransparency)/100)
				// The fade and its backing must both let the backdrop through.
				remaining := 255 - int(background.A)
				limit := uint8(255 - remaining*remaining/255)
				if got := img.RGBAAt(x, y).A; got > limit+1 {
					t.Fatalf("sidebar fade alpha %d exceeds transparent layers' alpha %d", got, limit)
				}
			})
		}
	}
}

func TestShellBuildersUseExplicitTranslator(t *testing.T) {
	previous := i18n.SetLocale("en")
	defer i18n.SetLocale(previous)
	translator := i18n.NewTranslator("zh-Hans")
	nav := buildNavViewState(translator, navViewStateInput{Current: "/home"})
	if nav.Settings.Title != translator.T("Settings") {
		t.Errorf("settings title %q, want %q", nav.Settings.Title, translator.T("Settings"))
	}
	logs := buildLogsViewState(translator, nil, "", "", false)
	if logs.Source != translator.T("All sources") {
		t.Errorf("log source %q, want %q", logs.Source, translator.T("All sources"))
	}
}

func TestAutoRail(t *testing.T) {
	a, _, tt := newTestApp(t)
	frames(tt)
	if a.railMode() {
		t.Fatal("rail at the default size")
	}
	tt.SetSize(windowMinWidth, windowMinHeight)
	frames(tt)
	if !a.railMode() || !has(tt, "Show sidebar") {
		t.Fatal("no rail in a narrow window")
	}
	if a.prefs.Appearance.Rail || a.prefs.Appearance.RailChosen {
		t.Error("the automatic rail was saved")
	}
	// The user's choice wins, at any width.
	click(t, tt, "Show sidebar")
	if a.railMode() || !a.prefs.Appearance.RailChosen {
		t.Fatalf("chose the sidebar: rail %v %+v", a.railMode(), a.prefs.Appearance)
	}
	tt.SetSize(windowWidth, windowHeight)
	frames(tt)
	click(t, tt, "Show icons only")
	if !a.railMode() {
		t.Fatal("chose the rail")
	}
	// Settings → Appearance: back to automatic.
	a.navigate("/settings/appearance")
	click(t, tt, "Automatic")
	if ap := a.settings.Get().Appearance; ap.Rail || ap.RailChosen || a.railMode() {
		t.Fatalf("automatic: %+v", ap)
	}
	click(t, tt, "Icons only")
	if ap := a.settings.Get().Appearance; !ap.Rail || !ap.RailChosen {
		t.Fatalf("icons only: %+v", ap)
	}
	click(t, tt, "Names and icons")
	if ap := a.settings.Get().Appearance; ap.Rail || !ap.RailChosen {
		t.Fatalf("names and icons: %+v", ap)
	}
	// An older document's rail stays a rail.
	if !(&app{shellState: shellState{prefs: settings.Settings{Appearance: settings.Appearance{Rail: true}}}}).railMode() {
		t.Error("older rail")
	}
}

func TestStartHidden(t *testing.T) {
	on := settings.General{MenuBar: true, CloseToTray: true}
	if startHidden(false, on) || !startHidden(true, on) {
		t.Error("menu bar and close to tray")
	}
	if startHidden(true, settings.General{MenuBar: false, CloseToTray: true}) || startHidden(true, settings.General{MenuBar: true}) {
		t.Error("a window that would not come back")
	}
}

// TestRailTooltipsShowBesideIcons covers #5060: hovering the top icon of the
// collapsed sidebar must not draw its tooltip over the title bar's window
// buttons, and rail icon hints must appear beside the icon column.
func TestRailTooltipsShowBesideIcons(t *testing.T) {
	a, _, tt := newTestApp(t)
	tt.SetTitleBar(ui.TitleBar{Left: 78, Height: titleBarHeight})
	a.updateSettings(func(s *settings.Settings) {
		s.Appearance.Rail, s.Appearance.RailChosen = true, true
	})
	frames(tt)

	topBtn, ok := tt.Find("Show sidebar")
	if !ok {
		t.Fatal("Show sidebar button is missing")
	}
	tt.Move(topBtn.X+topBtn.W/2, topBtn.Y+topBtn.H/2)
	frames(tt)
	before := cloneRGBA(tt.Image())

	tt.Advance(time.Second)
	frames(tt)
	after := tt.Image()

	diff, changed := diffBounds(before, after, 20)
	if !changed {
		t.Fatal("Show sidebar tooltip did not appear")
	}
	if diff.Min.Y < int(titleBarHeight) {
		t.Errorf("Show sidebar tooltip overlaps the title bar: diff=%v, titleBarHeight=%v", diff, titleBarHeight)
	}
	if diff.Min.X < int(topBtn.X+topBtn.W) {
		t.Errorf("Show sidebar tooltip is not to the right of the icon: diff=%v, button=%+v", diff, topBtn)
	}

	// Other rail icons also show their hints beside the rail rather than over the icon above.
	searchBtn, ok := tt.Find("Command palette")
	if !ok {
		t.Fatal("Command palette button is missing")
	}
	tt.Move(searchBtn.X+searchBtn.W/2, searchBtn.Y+searchBtn.H/2)
	tt.Advance(time.Second)
	frames(tt)
	tip, ok := tt.Find("Command palette (⌘K)")
	if !ok {
		t.Fatal("Command palette tooltip did not appear")
	}
	if tip.X < searchBtn.X+searchBtn.W {
		t.Errorf("Command palette tooltip is not to the right of the icon: tip=%+v, button=%+v", tip, searchBtn)
	}
}

func diffBounds(a, b *image.RGBA, threshold int) (image.Rectangle, bool) {
	bounds := a.Bounds()
	minX, minY := bounds.Max.X, bounds.Max.Y
	maxX, maxY := bounds.Min.X, bounds.Min.Y
	changed := false
	for y := bounds.Min.Y; y < bounds.Max.Y; y++ {
		for x := bounds.Min.X; x < bounds.Max.X; x++ {
			ca, cb := a.RGBAAt(x, y), b.RGBAAt(x, y)
			if absDiff(ca.R, cb.R) > threshold || absDiff(ca.G, cb.G) > threshold || absDiff(ca.B, cb.B) > threshold || absDiff(ca.A, cb.A) > threshold {
				changed = true
				if x < minX {
					minX = x
				}
				if y < minY {
					minY = y
				}
				if x+1 > maxX {
					maxX = x + 1
				}
				if y+1 > maxY {
					maxY = y + 1
				}
			}
		}
	}
	return image.Rect(minX, minY, maxX, maxY), changed
}

func absDiff(a, b uint8) int {
	if a > b {
		return int(a - b)
	}
	return int(b - a)
}
