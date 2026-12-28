package main

import (
	"image"
	"image/color"
	"testing"
	"time"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/activity"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
)

// TestHomeInsightsSharesActivityEdges: the shared face fills the page column,
// just like the activity and models cards, at every window width.
func TestHomeInsightsSharesActivityEdges(t *testing.T) {
	a, tt := homeTester(t)
	untilActivity(t, tt, "log read", func() bool { return a.act.loaded })
	for _, width := range []int{1000, 1400} {
		tt.SetSize(width, 1600)
		frames(tt)
		share, ok := tt.Find("Me and Voxt, lately")
		if !ok {
			t.Fatalf("width %d: the home insights card is missing", width)
		}
		left, right := share.X-insightsPad, share.X+share.W+insightsPad
		for _, cardTitle := range []string{"Activity", "Models"} {
			title, ok := tt.Find(cardTitle)
			if !ok {
				t.Fatalf("width %d: no %s card", width, cardTitle)
			}
			cardLeft, cardRight := homeShareCardRun(tt.Image(), int(title.Y)+45, int(title.X)+4)
			if absFloat(left-cardLeft) > 2 || absFloat(right-cardRight) > 2 {
				t.Errorf("width %d: insights edges %.1f…%.1f, %s edges %.1f…%.1f", width, left, right, cardTitle, cardLeft, cardRight)
			}
		}
	}
}

func homeShareCardRun(img *image.RGBA, y, x int) (float32, float32) {
	c := img.RGBAAt(x, y)
	left := x
	for left > 0 && img.RGBAAt(left-1, y) == c {
		left--
	}
	right := x + 1
	for right < img.Bounds().Dx() && img.RGBAAt(right, y) == c {
		right++
	}
	return float32(left), float32(right)
}

func absFloat(v float32) float32 {
	if v < 0 {
		return -v
	}
	return v
}

// TestHomeInsightsUsesAppPalette: the default face and its exported picture
// use the window's tokens, including the activity card's green heatmap.
func TestHomeInsightsUsesAppPalette(t *testing.T) {
	for _, dark := range []bool{false, true} {
		var log activity.Log
		for range 12 {
			log.Add(time.Now(), activity.Result{Chars: 1})
		}
		face := buildInsightsFace(i18n.CurrentTranslator(), log, time.Now(), insightsCardHighlights, 0)
		img := ui.Render(func(c *ui.Context) {
			th := ui.LightTheme()
			if dark {
				th = ui.DarkTheme()
			}
			styleTheme(th, "")
			c.SetTheme(th)
			insightsCardFace(c, &face, insightsSettled, false)
		}, insightsCardW, insightsCardH, 1)
		k := paletteTokens("", dark)
		if got := img.RGBAAt(4, 4); got != rgbaOf(k.Bg) {
			t.Errorf("dark=%v: background %v, want app background %v", dark, got, rgbaOf(k.Bg))
		}
		panel := k.Raised
		if dark {
			panel = k.Ink(.035).Over(k.Bg)
		}
		if got := img.RGBAAt(50, 90); !colorNear(got, rgbaOf(panel)) {
			t.Errorf("dark=%v: tile %v, want app panel %v", dark, got, rgbaOf(panel))
		}
		if !imageHasColor(img, rgbaOf(k.Accent)) {
			t.Errorf("dark=%v: the active heatmap square is not the app accent %v", dark, rgbaOf(k.Accent))
		}
		if dark && int(k.Bg.R)+int(k.Bg.G)+int(k.Bg.B) >= 180 {
			t.Errorf("the dark app background %v is not dark", k.Bg)
		}
	}
}

func rgbaOf(c ui.Color) color.RGBA {
	return color.RGBA{R: c.R, G: c.G, B: c.B, A: 255}
}

func colorNear(a, b color.RGBA) bool {
	return absFloat(float32(int(a.R)-int(b.R))) <= 1 &&
		absFloat(float32(int(a.G)-int(b.G))) <= 1 &&
		absFloat(float32(int(a.B)-int(b.B))) <= 1
}

func imageHasColor(img *image.RGBA, want color.RGBA) bool {
	for y := img.Bounds().Min.Y; y < img.Bounds().Max.Y; y++ {
		for x := img.Bounds().Min.X; x < img.Bounds().Max.X; x++ {
			if img.RGBAAt(x, y) == want {
				return true
			}
		}
	}
	return false
}

func TestInsightsExportKeepsAppPaletteAndSize(t *testing.T) {
	face := buildInsightsFace(i18n.CurrentTranslator(), activity.Log{}, time.Now(), insightsCardHighlights, 0)
	img := renderInsightsCard(&face)
	if got := img.Bounds(); got.Dx() != 3*insightsCardW || got.Dy() != 3*insightsCardH {
		t.Fatalf("export size %v, want %d×%d", got, 3*insightsCardW, 3*insightsCardH)
	}
	if got := color.RGBAModel.Convert(img.At(12, 12)).(color.RGBA); got != rgbaOf(defaultLightTokens.Bg) {
		t.Errorf("export background %v, want app background %v", got, rgbaOf(defaultLightTokens.Bg))
	}
}
