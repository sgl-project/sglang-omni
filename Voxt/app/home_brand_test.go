package main

import (
	"testing"

	"github.com/egoist/mygo/ui"
)

// TestHomeKeepsTheBrand: "by SGLang Omni" left Home when the card that held
// it was taken off.
func TestHomeKeepsTheBrand(t *testing.T) {
	host, err := loadMeetingDemoHost("testdata/meeting")
	if err != nil {
		t.Fatal(err)
	}
	for fixture, title := range map[string]string{"en/home-empty": "Home", "en/home-normal": "Home", "zh-Hans/home-normal": "首页"} {
		selectMeetingDemoFixture(t, host, fixture)
		tt := newMeetingDemoTester(t, host)
		for _, width := range []int{windowMinWidth, windowWidth, 1600} {
			tt.SetSize(width, 900)
			frames(tt)
			brand, ok := tt.Find("Voxt by SGLang Omni")
			home, okHome := tt.Find(title)
			if !ok || !okHome || brand.W < 100 || brand.X < home.X+home.W || brand.X+brand.W > float32(width) ||
				absFloat(brand.Y+brand.H/2-home.Y-home.H/2) > 3 {
				t.Errorf("%s, width %d: the brand %v is not whole beside the title %v", fixture, width, brand, home)
			}
		}
	}
}

// TestHomeBrandShowsInBothAppearances: Voxt was white on the light window.
func TestHomeBrandShowsInBothAppearances(t *testing.T) {
	for _, dark := range []bool{false, true} {
		img := ui.Render(func(c *ui.Context) {
			th := ui.LightTheme()
			if dark {
				th = ui.DarkTheme()
			}
			styleThemeMode(th, "", false)
			c.SetTheme(th)
			ui.Row(c).Background(tok(th).Bg).Children(func() { homeBrand(c) })
		}, 200, 20, 1)
		background := int(rgbaOf(paletteTokensMode("", dark, false).Bg).G)
		for name, from := range map[string]int{"Voxt": 0, "SGLang Omni": 90} {
			strongest := 0
			for y := range 20 {
				for x := from; x < from+50; x++ {
					strongest = max(strongest, max(int(img.RGBAAt(x, y).G)-background, background-int(img.RGBAAt(x, y).G)))
				}
			}
			if strongest < 120 {
				t.Errorf("dark=%v: %s differs from the background by %d of 255 at most", dark, name, strongest)
			}
		}
	}
}
