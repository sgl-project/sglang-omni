package main

import (
	"fmt"
	"testing"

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
	// ⌘B opens the sidebar from the automatic rail at the first press.
	a.updateSettings(func(s *settings.Settings) { s.Appearance.Rail, s.Appearance.RailChosen = false, false })
	tt.SetSize(windowMinWidth, windowMinHeight)
	frames(tt)
	if !a.railMode() {
		t.Fatal("no automatic rail before ⌘B")
	}
	tt.Key(ui.Cmd, ui.KeyB)
	frames(tt)
	if a.railMode() || !has(tt, "Show icons only") {
		t.Error("⌘B did not open the sidebar from the automatic rail")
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

// TestFoldedSidebarHoldsTheWindowButtons locks what Chenyang Zhao chose: on a
// Mac the folded sidebar is 98 wide, so that its edge is right of the three
// window buttons and the icons stay in its middle. Do not change this without
// their permission. Without window buttons at the left, as on Windows and in
// full screen, it stays 52 wide.
func TestFoldedSidebarHoldsTheWindowButtons(t *testing.T) {
	// Where macOS draws the last of the three buttons ends.
	const buttonsEnd = 79
	for _, c := range []struct {
		name        string
		left, scale float32
		want        int
	}{
		{"Mac", 80, 1, 98},
		{"Mac, interface at 125%", 80, 1.25, 98},
		{"Mac, interface at 90%", 80, .9, 98},
		{"no window buttons", 0, 1, railWidth},
	} {
		for _, dark := range []bool{false, true} {
			a, _, tt := newTestApp(t)
			setSnapshotMode(a, tt, dark)
			a.updateSettings(func(s *settings.Settings) { s.Appearance.Scale = float64(c.scale) })
			tt.SetTitleBar(ui.TitleBar{Height: titleBarHeight, Left: c.left})
			tt.SetSize(windowMinWidth, windowMinHeight)
			a.setRail(true)
			a.navigate("/history")
			frames(tt)
			// The edge of the sidebar is the first change of colour from the left
			// in the title bar, over the page's title and next to the buttons.
			img := tt.Image()
			edge := 1
			for edge < img.Rect.Dx() && img.RGBAAt(edge, 4) == img.RGBAAt(0, 4) {
				edge++
			}
			if edge != c.want || c.left > 0 && edge <= buttonsEnd {
				t.Errorf("%s, dark %v: the sidebar ends at %d, want %d", c.name, dark, edge, c.want)
			}
			for y := range img.Rect.Dy() {
				if img.RGBAAt(edge, y) != img.RGBAAt(edge, 4) {
					t.Errorf("%s, dark %v: the edge is not straight at %d", c.name, dark, y)
					break
				}
			}
			icon, ok := tt.Find("Show sidebar")
			if mid := icon.X + icon.W/2; !ok || mid < float32(c.want)/2-1 || mid > float32(c.want)/2+1 {
				t.Errorf("%s, dark %v: an icon at %v in a sidebar %d wide", c.name, dark, icon, c.want)
			}
		}
	}
}
