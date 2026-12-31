package main

import (
	"fmt"
	"slices"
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
	// An older document's rail stays a rail.
	if !(&app{shellState: shellState{prefs: settings.Settings{Appearance: settings.Appearance{Rail: true}}}}).railMode() {
		t.Error("older rail")
	}
}

func TestRailClearsWindowControls(t *testing.T) {
	const controlsRight = 80
	for _, dark := range []bool{false, true} {
		t.Run(fmt.Sprintf("dark=%t", dark), func(t *testing.T) {
			a, _, tt := newTestApp(t)
			setSnapshotMode(a, tt, dark)
			tt.SetTitleBar(ui.TitleBar{Height: titleBarHeight, Left: controlsRight})
			a.setRail(false)
			a.navigate("/history")
			frames(tt)
			hide, ok := tt.Find("Show icons only")
			if !ok || hide.X < controlsRight {
				t.Fatalf("the sidebar's button at %+v, over the window controls (to %d)", hide, controlsRight)
			}
			x, y := hide.X+hide.W/2, hide.Y+hide.H/2
			tt.ClickAt(x, y)
			frames(tt)
			if !a.railMode() {
				t.Fatal("no rail after the click")
			}
			img := tt.Image()
			bar := img.RGBAAt(0, 0)
			for py := range titleBarHeight {
				for px := range controlsRight {
					if got := img.RGBAAt(px, py); got != bar {
						t.Fatalf("behind the window controls: %v at %d,%d, %v at the corner", got, px, py, bar)
					}
				}
			}
			show, ok := tt.Find("Show sidebar")
			if !ok || show != hide {
				t.Errorf("the button moved from %+v to %+v", hide, show)
			}
			title := false
			for _, shown := range shownTexts(tt) {
				if shown.text == "History" && shown.box.Y+shown.box.H <= titleBarHeight && shown.box.X > railWidth {
					title = true
					if shown.box.X < show.X+show.W {
						t.Errorf("the title at %+v, under the button at %+v", shown.box, show)
					}
				}
			}
			if !title {
				t.Error("no title in the title bar")
			}
			tt.ClickAt(x, y)
			frames(tt)
			if a.railMode() {
				t.Error("a second click in place did not bring the sidebar back")
			}
		})
	}
}

func TestSidebarToggleWithoutWindowControls(t *testing.T) {
	a, _, tt := newTestApp(t)
	setSnapshotMode(a, tt, false)
	tt.SetTitleBar(ui.TitleBar{Height: titleBarHeight, Left: 80})
	a.setRail(true)
	a.navigate("/history")
	frames(tt)
	tt.SetTitleBar(ui.TitleBar{})
	frames(tt)
	img := tt.Image()
	rail, page := img.RGBAAt(1, titleBarHeight+10), img.RGBAAt(railWidth+4, 1)
	if top := img.RGBAAt(1, 1); top != rail || top == page {
		t.Errorf("the rail's top is %v, want the rail's %v, not the page's %v", top, rail, page)
	}
	show, ok := tt.Find("Show sidebar")
	if want := (ui.Rect{X: (railWidth - sidebarToggleWidth) / 2, Y: titleBarHeight - sp1 - 24, W: sidebarToggleWidth, H: 24}); !ok || show != want {
		t.Errorf("the rail's button at %+v, want %+v", show, want)
	}
	buttons := 0
	for _, shown := range shownTexts(tt) {
		if shown.text == "Show sidebar" {
			buttons++
		}
	}
	if buttons != 1 {
		t.Errorf("%d buttons show the sidebar, want one", buttons)
	}
	title := slices.IndexFunc(shownTexts(tt), func(shown shownText) bool {
		return shown.text == "History" && shown.box.X == railWidth+1+sp5 && shown.box.Y+shown.box.H <= titleBarHeight
	})
	if title < 0 {
		t.Errorf("the title is not %d from the rail: %+v", sp5, shownTexts(tt))
	}
	click(t, tt, "Show sidebar")
	hide, ok := tt.Find("Show icons only")
	if right := a.shellLocal().nav.sideW - sp2; a.railMode() || !ok || hide.X+hide.W != right {
		t.Errorf("rail %v, the sidebar's button at %+v, want its right edge at %v", a.railMode(), hide, right)
	}
	click(t, tt, "Show icons only")
	if !a.railMode() {
		t.Error("no rail after the click")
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
