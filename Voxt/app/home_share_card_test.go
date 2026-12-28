package main

import (
	"image"
	"image/color"
	"image/png"
	"os"
	"runtime"
	"testing"
	"time"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/activity"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
)

// TestHomeShowsOneInsightsPresentation: Home's shared face leaves the
// activity card's totals and calendar out, while keeping streaks and days.
func TestHomeShowsOneInsightsPresentation(t *testing.T) {
	face := homeShareCardTestFace()
	tt := ui.NewTester(func(c *ui.Context) {
		homeInsights(c, &homeViewState{Insights: &face, KeepHistory: true})
	}, insightsCardW, insightsCardH)
	frames(tt)
	for _, duplicate := range []string{"Characters dictated", "Time saved", "Average speed", "Time spoken"} {
		if tt.HasText(duplicate) {
			t.Errorf("Home's shared face repeats the activity card's %q total", duplicate)
		}
	}
	for _, streak := range []string{"Active days", "Current streak", "Longest streak"} {
		if !tt.HasText(streak) {
			t.Errorf("Home's shared face lost its unique %q stat: %q", streak, tt.Texts())
		}
	}
	active, ok := tt.Find("Active days")
	if !ok {
		t.Fatalf("no Active days tile in %q", tt.Texts())
	}
	accent := rgbaOf(paletteTokensMode("", false, false).Accent)
	calendar := image.Rect(insightsCardW-220, max(0, int(active.Y)-8), insightsCardW-20, min(insightsCardH, int(active.Y)+80))
	if imageHasColorInRect(tt.Image(), accent, calendar) {
		t.Error("Home's shared face still draws a second activity calendar")
	}
}

func imageHasColorInRect(img *image.RGBA, want color.RGBA, area image.Rectangle) bool {
	for y := area.Min.Y; y < area.Max.Y; y++ {
		for x := area.Min.X; x < area.Max.X; x++ {
			if img.RGBAAt(x, y) == want {
				return true
			}
		}
	}
	return false
}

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
		left, right := share.X, share.X+share.W
		for _, cardTitle := range []string{"Activity", "Models"} {
			title, ok := tt.Find(cardTitle)
			if !ok {
				t.Fatalf("width %d: no %s card", width, cardTitle)
			}
			// Measure the widest run in the card's top padding. A fixed row
			// can land on a model's contents, whose width depends on the
			// platform's font metrics rather than on the card's own edges.
			cardLeft, cardRight := float32(0), float32(0)
			widest := float32(-1)
			x := int(title.X) + 4
			for offset := 25; offset <= 50; offset++ {
				y := int(title.Y) + offset
				if tt.Image().RGBAAt(x, y) != (color.RGBA{R: 255, G: 255, B: 255, A: 255}) {
					continue
				}
				runLeft, runRight := homeShareCardRun(tt.Image(), y, x)
				if runRight-runLeft > widest {
					cardLeft, cardRight, widest = runLeft, runRight, runRight-runLeft
				}
			}
			if widest < 0 {
				t.Fatalf("width %d: no card padding row below %s", width, cardTitle)
			}
			if absFloat(left-cardLeft) > 2 || absFloat(right-cardRight) > 2 {
				t.Errorf("width %d: insights edges %.1f…%.1f, %s edges %.1f…%.1f", width, left, right, cardTitle, cardLeft, cardRight)
			}
		}
	}
}

// TestHomeInsightsVisibleCardSharesActivityEdges: the white card content on
// Home shares the activity card's edges. The root can fill the page column
// while the visible content is still inset by the share card's own padding.
func TestHomeInsightsVisibleCardSharesActivityEdges(t *testing.T) {
	a, tt := homeTester(t)
	untilActivity(t, tt, "log read", func() bool { return a.act.loaded })
	tt.SetScale(2)
	for _, width := range []int{windowMinWidth, 1000, 1400, 1572} {
		tt.SetSize(width, 1600)
		frames(tt)
		activity, ok := tt.Find("Activity")
		if !ok {
			t.Fatalf("width %d: no Activity card", width)
		}
		share, ok := tt.Find("Me and Voxt, lately")
		if !ok {
			t.Fatalf("width %d: the home insights card is missing", width)
		}
		scale := float32(tt.Image().Bounds().Dx()) / float32(width)
		img := tt.Image()
		activityY := int((activity.Y + 45) * scale)
		activityLeft, activityRight := homeShareCardRun(img, activityY, int((activity.X+4)*scale))
		activityColor := img.RGBAAt(int(activityLeft)+8, activityY)

		// Find a row crossing both stat tiles, away from their borders. The
		// visible card edges are the tile edges, not the share face's root.
		leftX := int(share.X*scale) + 8
		rightX := int((share.X+share.W)*scale) - 8
		bestWidth, shareLeft, shareRight := float32(-1), float32(0), float32(0)
		bestY := 0
		for dy := float32(20); dy < insightsCardH-20; dy++ {
			y := int((share.Y + dy) * scale)
			if y >= img.Bounds().Dy() {
				break
			}
			if img.RGBAAt(leftX, y) != activityColor || img.RGBAAt(rightX, y) != activityColor {
				continue
			}
			left, leftEnd := homeShareCardRun(img, y, leftX)
			right, rightEnd := homeShareCardRun(img, y, rightX)
			width := leftEnd - left + rightEnd - right
			if width > bestWidth {
				bestWidth, shareLeft, shareRight, bestY = width, left, rightEnd, y
			}
		}
		if bestWidth < 0 {
			t.Fatalf("width %d: no share stat row in %v", width, share)
		}
		if absFloat(shareLeft-activityLeft) > 2 || absFloat(shareRight-activityRight) > 2 {
			t.Errorf("width %d, y %d: visible insights edges %.1f…%.1f, Activity edges %.1f…%.1f",
				width, bestY, shareLeft, shareRight, activityLeft, activityRight)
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
// tokens in every appearance without repeating the activity card's heatmap.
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
			if imageHasColor(img, rgbaOf(k.Accent)) {
				t.Errorf("dark=%v: Home repeats the activity card's app-accent heatmap", dark)
			}
			if dark && int(k.Bg.R)+int(k.Bg.G)+int(k.Bg.B) >= 180 {
				t.Errorf("the dark app background %v is not dark", k.Bg)
			}
		})
	}
}

// TestHomeInsightsNamesShowInBothAppearances: "Voxt by SGL-omni" and the
// large numbers were white on the light window's near-white card.
func TestHomeInsightsNamesShowInBothAppearances(t *testing.T) {
	now := time.Date(2027, 2, 6, 18, 0, 0, 0, time.Local)
	var log activity.Log
	log.Add(now, activity.Result{Chars: 400, Spoken: 400, Audio: 2 * time.Minute})
	for _, dark := range []bool{false, true} {
		for kind, areas := range map[string][]image.Rectangle{
			insightsCardHighlights: {image.Rect(60, 345, 125, 380), image.Rect(165, 345, 290, 380)},
			insightsCardCharacters: {image.Rect(24, 80, 300, 200)},
			insightsCardStreak:     {image.Rect(24, 130, 100, 260)},
			insightsCardSaved:      {image.Rect(24, 60, 300, 140)},
		} {
			face := buildInsightsFace(i18n.NewTranslator("en"), log, now, kind, 0)
			img := ui.Render(func(c *ui.Context) {
				th := ui.LightTheme()
				if dark {
					th = ui.DarkTheme()
				}
				styleThemeMode(th, "", false)
				c.SetTheme(th)
				insightsCardFace(c, &face, insightsSettled, false, insightsAppPalette(c))
			}, insightsCardW, insightsCardH, 1)
			background := rgbaOf(paletteTokensMode("", dark, false).Bg)
			for _, area := range areas {
				strongest := float32(0)
				for y := area.Min.Y; y < area.Max.Y; y++ {
					for x := area.Min.X; x < area.Max.X; x++ {
						strongest = max(strongest, absFloat(float32(int(img.RGBAAt(x, y).G)-int(background.G))))
					}
				}
				if strongest < 120 {
					t.Errorf("dark=%v, %s: %v differs from the background by %.0f of 255 at most", dark, kind, area, strongest)
				}
			}
		}
	}
}

func rgbaOf(c ui.Color) color.RGBA {
	return color.RGBA{R: c.R, G: c.G, B: c.B, A: 255}
}

func colorNear(a, b color.RGBA) bool {
	return colorDistance(a, b) <= 1
}

func colorDistance(a, b color.RGBA) float32 {
	return max(
		absFloat(float32(int(a.R)-int(b.R))),
		absFloat(float32(int(a.G)-int(b.G))),
		absFloat(float32(int(a.B)-int(b.B))),
	)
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
// picture Copy and Save produce. The golden was rendered on macOS; CI Macs round
// the gradient one or two levels differently, so a channel may differ by three.
func TestInsightsExportMatchesGolden(t *testing.T) {
	if runtime.GOOS != "darwin" {
		t.Skip("macOS only: the golden uses macOS CoreText and gradient rasterization")
	}
	face := homeShareCardTestFace()
	got := renderInsightsCard(&face)
	if got.Bounds().Dx() != 3*insightsCardW || got.Bounds().Dy() != 3*insightsCardH {
		t.Fatalf("export size %v, want %d×%d", got.Bounds(), 3*insightsCardW, 3*insightsCardH)
	}
	golden := "testdata/home-insights-export.png"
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
	differences, largest := 0, float32(0)
	for y := got.Bounds().Min.Y; y < got.Bounds().Max.Y; y++ {
		for x := got.Bounds().Min.X; x < got.Bounds().Max.X; x++ {
			gotColor := color.RGBAModel.Convert(got.At(x, y)).(color.RGBA)
			wantColor := color.RGBAModel.Convert(want.At(x, y)).(color.RGBA)
			distance := colorDistance(gotColor, wantColor)
			largest = max(largest, distance)
			if gotColor.A != wantColor.A || distance > 3 {
				if differences == 0 {
					t.Errorf("first export difference at (%d,%d): %v, want %v", x, y, gotColor, wantColor)
				}
				differences++
			}
		}
	}
	if differences != 0 {
		t.Errorf("export differs from origin/main golden at %d pixels, by up to %v levels", differences, largest)
	}
}

// TestInsightsExportKeepsSharePalette runs on every platform, including where
// the pixel golden is skipped: Copy and Save keep the share gradient instead
// of following Home's app palette.
func TestInsightsExportKeepsSharePalette(t *testing.T) {
	face := homeShareCardTestFace()
	exported := renderInsightsCard(&face)
	for _, theme := range []struct {
		name        string
		dark, black bool
	}{{"light", false, false}, {"dark", true, false}, {"pure black", true, true}} {
		t.Run(theme.name, func(t *testing.T) {
			home := ui.Render(func(c *ui.Context) {
				th := ui.LightTheme()
				if theme.dark {
					th = ui.DarkTheme()
				}
				styleThemeMode(th, "", theme.black)
				c.SetTheme(th)
				insightsCardFace(c, &face, insightsSettled, false, insightsAppPalette(c))
			}, insightsCardW, insightsCardH, 3)

			// An empty part of the backdrop, away from text and rounded card
			// edges, so this compares palettes rather than font rendering.
			const x, y = 42, 84
			got := color.RGBAModel.Convert(exported.At(x, y)).(color.RGBA)
			app := color.RGBAModel.Convert(home.At(x, y)).(color.RGBA)
			if got == app {
				t.Errorf("export background %v matches Home's %s app palette instead of the share gradient", got, theme.name)
			}
		})
	}
}
