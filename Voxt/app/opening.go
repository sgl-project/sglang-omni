package main

import (
	"embed"
	"math"
	"time"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
)

//go:embed assets/opening/*.png
var openingFiles embed.FS

var (
	openingMicrophone  = openingImage("microphone")
	openingBlink       = openingImage("microphone-blink")
	openingOrange      = openingImage("star-orange")
	openingPeach       = openingImage("star-peach")
	openingWordmark    = openingImage("voxt-wordmark")
	openingAttribution = openingImage("attribution")
)

func openingImage(name string) *ui.Bitmap {
	encoded, err := openingFiles.ReadFile("assets/opening/" + name + ".png")
	if err != nil {
		panic(err)
	}
	bitmap, err := ui.DecodeBitmap(encoded)
	if err != nil {
		panic(err)
	}
	return bitmap
}

func openingProgress(elapsed, start, duration time.Duration) float32 {
	progress := min(max(float64(elapsed-start)/float64(duration), 0), 1)
	return float32(1 - math.Pow(1-progress, 3))
}

// openingView plays the first-use opening (#4173) before the setup guide.
func openingView(c *ui.Context, state *openingViewState) {
	elapsed := state.Elapsed
	c.After(time.Second / 60)
	entrance := openingProgress(elapsed, 0, 450*time.Millisecond)
	wordmark := openingProgress(elapsed, time.Second, 500*time.Millisecond)
	attribution := openingProgress(elapsed, 1600*time.Millisecond, 600*time.Millisecond)
	orange := openingProgress(elapsed, 750*time.Millisecond, 440*time.Millisecond)
	peach := openingProgress(elapsed, 970*time.Millisecond, 420*time.Millisecond)
	hat := openingProgress(elapsed, 300*time.Millisecond, 380*time.Millisecond)
	tilt := -4 * (openingProgress(elapsed, 450*time.Millisecond, 280*time.Millisecond) - openingProgress(elapsed, 1000*time.Millisecond, 300*time.Millisecond))
	microphone := openingMicrophone
	if elapsed >= 730*time.Millisecond && elapsed < 830*time.Millisecond {
		microphone = openingBlink
	}
	ui.Column(c.Key("opening")).Fill().Background(ui.Hex("#141414")).Center().Label(i18n.T("Welcome to Voxt")).Children(func() {
		ui.Row(c).Gap(32).AlignItems(ui.Center).Translate(8, 0).Children(func() {
			ui.Box(c).Size(190, 190).Radius(45.6).Background(ui.Hex("#151515")).
				Opacity(entrance).Scale(.96+.04*entrance, .96+.04*entrance).Translate(0, 8*(1-entrance)).Children(func() {
				ui.Box(c.Key("mascot")).Absolute().Left(45).Top(24).Size(100, 142).Rotate(tilt).Children(func() {
					ui.Image(c, microphone).Absolute().Left(0).Top(0).Size(100, 142)
					openingHat(c, state.Outfit, hat)
				})
				ui.Image(c, openingOrange).Absolute().Left(131).Top(22).Size(38, 38).Opacity(orange).Scale(.35+.65*orange, .35+.65*orange)
				ui.Image(c, openingPeach).Absolute().Left(152).Top(63).Size(24, 24).Opacity(peach).Scale(.35+.65*peach, .35+.65*peach)
			})
			ui.Column(c).Width(218).Gap(18).Children(func() {
				ui.Image(c, openingWordmark).Size(218, 60).Opacity(wordmark).Translate(0, 4*(1-wordmark))
				ui.Image(c, openingAttribution).Size(218, 29.08).Opacity(attribution).Translate(0, 4*(1-attribution))
			})
		})
	})
}

// openingUnit is a mascot unit in DIPs: the picture of the microphone is
// 400 units wide.
const openingUnit = 100.0 / 400

// openingHat drops the day's hat onto the microphone as progress goes
// to 1.
func openingHat(c *ui.Context, outfit string, progress float32) {
	for i, piece := range mascotPieces(outfit) {
		ui.Image(c.Key(i), piece.SVG).Absolute().Left(piece.Box[0]*openingUnit).Top(piece.Box[1]*openingUnit).
			Size(piece.Box[2]*openingUnit, piece.Box[3]*openingUnit).Opacity(progress).Translate(0, -18*(1-progress))
	}
}
