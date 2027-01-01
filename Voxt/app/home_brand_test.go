package main

import (
	"image"
	"testing"

	"github.com/egoist/mygo/ui"
)

// TestHomeKeepsTheBrand: the brand left Home when the card that held it was
// taken off, and later clashed with the page title in font and size.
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
			brand, ok := tt.Find("Voxt × SGLang Omni")
			home, okHome := tt.Find(title)
			if !ok || !okHome || brand.W < 100 || brand.X < home.X+home.W || brand.X+brand.W > float32(width) ||
				absFloat(brand.Y+brand.H/2-home.Y-home.H/2) > 3 || title == "Home" && absFloat(brand.H-home.H) > .5 {
				t.Errorf("%s, width %d: the brand %v is not whole beside the title %v and as tall as it", fixture, width, brand, home)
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
		}, 200, 24, 1)
		background := int(rgbaOf(paletteTokensMode("", dark, false).Bg).G)
		for name, from := range map[string]int{"Voxt": 0, "SGLang Omni": 90} {
			strongest := 0
			for y := range 24 {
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

// TestChineseTitleIsAsBoldAsTheBrand: "首页" looked thin beside the bold names.
func TestChineseTitleIsAsBoldAsTheBrand(t *testing.T) {
	for _, dark := range []bool{false, true} {
		ink := func(draw func(c *ui.Context)) (sum int) {
			img := ui.Render(func(c *ui.Context) {
				th := ui.LightTheme()
				if dark {
					th = ui.DarkTheme()
				}
				styleThemeMode(th, "", false)
				c.SetTheme(th)
				ui.Row(c).Background(tok(th).Bg).Children(func() { draw(c) })
			}, 60, 30, 2)
			background := int(rgbaOf(paletteTokensMode("", dark, false).Bg).G)
			for i := 1; i < len(img.Pix); i += 4 {
				sum += max(int(img.Pix[i])-background, background-int(img.Pix[i]))
			}
			return sum
		}
		title := ink(func(c *ui.Context) { barTitle(c, "首页") })
		plain := ink(func(c *ui.Context) {
			k := tok(c.Theme())
			ui.Text(c, "首页").FontSize(px(c.Theme(), fsSection)).FontWeight(700).TextColor(k.Text.Over(k.Bg)).SingleLine()
		})
		if plain == 0 || float64(title) < 1.08*float64(plain) {
			t.Errorf("dark=%v: the title has %d ink, the font's own bold %d", dark, title, plain)
		}
	}
}

// TestLongChineseTitleIsCutOnce: both drawings of a Chinese title end in the
// same "…", at any width, and none goes past the room it has.
func TestLongChineseTitleIsCutOnce(t *testing.T) {
	const title = "周五下午的产品评审会议记录"
	draw := func(width float32, body func(c *ui.Context)) *image.RGBA {
		return ui.Render(func(c *ui.Context) {
			th := ui.LightTheme()
			styleThemeMode(th, "", false)
			c.SetTheme(th)
			ui.Row(c).Background(tok(th).Bg).Children(func() { ui.Row(c).Width(width).Children(func() { body(c) }) })
		}, 320, 30, 2)
	}
	single := func(c *ui.Context) {
		k := tok(c.Theme())
		ui.Text(c, title).FontSize(px(c.Theme(), fsSection)).FontWeight(700).TextColor(k.Text.Over(k.Bg)).SingleLine().Ellipsis("…").MinWidth(0)
	}
	right := func(img *image.RGBA) (x int) {
		for y := range img.Rect.Dy() {
			for at := range img.Rect.Dx() {
				if img.RGBAAt(at, y).G < 200 {
					x = max(x, at)
				}
			}
		}
		return x
	}
	for width := float32(40); width < 300; width += .5 {
		once, twice := right(draw(width, single)), right(draw(width, func(c *ui.Context) { barTitle(c, title) }))
		if once == 0 || twice < once || twice > once+2 {
			t.Errorf("width %v: the title ends at pixel %d, drawn once at %d", width, twice, once)
		}
	}
}
