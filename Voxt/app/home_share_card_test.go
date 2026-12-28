package main

import (
	"image"
	"image/color"
	"image/png"
	"os"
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

// homeShareCardTestFace is one settled home face with a full-strength active
// day, so the app accent itself appears in the heatmap.
func homeShareCardTestFace() insightsFaceViewState {
	now := time.Date(2027, 2, 6, 18, 0, 0, 0, time.Local)
	var log activity.Log
	for range 12 {
		log.Add(now, activity.Result{Chars: 400, Spoken: 400, Audio: 2 * time.Minute})
	}
	return buildInsightsFace(i18n.NewTranslator("en"), log, now, insightsCardHighlights, 0)
}

// TestHomeInsightsUsesAppPalette: the default home face uses the window's
// tokens in every appearance, including the activity card's green heatmap.
// The export has its own test below: it must not follow this palette.
func TestHomeInsightsUsesAppPalette(t *testing.T) {
	for _, theme := range []struct {
		name        string
		dark, black bool
	}{{"light", false, false}, {"dark", true, false}, {"pure black", true, true}} {
		t.Run(theme.name, func(t *testing.T) {
			dark := theme.dark
			face := homeShareCardTestFace()
			img := ui.Render(func(c *ui.Context) {
				th := ui.LightTheme()
				if dark {
					th = ui.DarkTheme()
				}
				styleThemeMode(th, "", theme.black)
				c.SetTheme(th)
				homeInsights(c, &homeViewState{Insights: &face, KeepHistory: true})
			}, 2*insightsCardW, insightsCardH, 1)
			k := paletteTokensMode("", dark, theme.black)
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
		})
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

// TestInsightsExportMatchesGolden: Home's theme parameter must never reach the
// picture Copy and Save produce. The golden was rendered from origin/main.
func TestInsightsExportMatchesGolden(t *testing.T) {
	face := homeShareCardTestFace()
	got := renderInsightsCard(&face)
	if got.Bounds().Dx() != 3*insightsCardW || got.Bounds().Dy() != 3*insightsCardH {
		t.Fatalf("export size %v, want %d×%d", got.Bounds(), 3*insightsCardW, 3*insightsCardH)
	}
	const golden = "testdata/home-insights-export.png"
	if os.Getenv("VOXTNEW_UPDATE_GOLDEN") == "1" {
		out, err := os.Create(golden)
		if err != nil {
			t.Fatal(err)
		}
		if err := png.Encode(out, got); err != nil {
			t.Fatal(err)
		}
		if err := out.Close(); err != nil {
			t.Fatal(err)
		}
		return
	}
	file, err := os.Open(golden)
	if err != nil {
		t.Fatal(err)
	}
	defer file.Close()
	want, err := png.Decode(file)
	if err != nil {
		t.Fatal(err)
	}
	if want.Bounds() != got.Bounds() {
		t.Fatalf("golden bounds %v, export %v", want.Bounds(), got.Bounds())
	}
	differences := 0
	for y := got.Bounds().Min.Y; y < got.Bounds().Max.Y; y++ {
		for x := got.Bounds().Min.X; x < got.Bounds().Max.X; x++ {
			gotColor := color.RGBAModel.Convert(got.At(x, y)).(color.RGBA)
			wantColor := color.RGBAModel.Convert(want.At(x, y)).(color.RGBA)
			if gotColor != wantColor {
				if differences == 0 {
					t.Errorf("first export difference at (%d,%d): %v, want %v", x, y, gotColor, wantColor)
				}
				differences++
			}
		}
	}
	if differences != 0 {
		t.Errorf("export differs from origin/main golden at %d pixels", differences)
	}
}
