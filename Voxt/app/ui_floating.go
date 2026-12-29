package main

import (
	"math"

	"github.com/egoist/mygo"
	"github.com/egoist/mygo/ui"
)

// hudSmoothing is whether the floating windows' text is drawn with Core
// Text's font smoothing. Off: smoothing emboldens light text the most,
// and their white text over the dark HUD looked heavy to the user (10-16).
// Voxt's SwiftUI text, measured on the Mac, has the smoothed weight (the
// same pixels as ours with it on); unsmoothed glyphs carry about a fifth
// less ink (docs/behavior.md 5.30). The main window keeps it.
const hudSmoothing = false

// hudContent is the content of a floating window showing view: its text
// as hudSmoothing says (MyGo patch 0005, ui.Content.FontSmoothing).
func hudContent(view func(*ui.Context)) *ui.Content {
	return ui.View(view).FontSmoothing(hudSmoothing)
}

// scaledCardFrame is a card window at Appearance.Scale. Positions stay put;
// scaledCardView lays the base card out at the physical size divided by scale.
func scaledCardFrame(frame mygo.Rectangle, scale float64) mygo.Rectangle {
	if scale <= 0 || scale == 1 {
		return frame
	}
	frame.Width = int(math.Round(float64(float32(frame.Width) * float32(scale))))
	frame.Height = int(math.Round(float64(float32(frame.Height) * float32(scale))))
	return frame
}

// cardUnits converts a native screen-point measurement to the card units
// scaledCardFrame and scaledCardView use. Native WebView heights need the same
// inverse conversion as pointer travel; content drags are already in card units.
func cardUnits(native int, scale float64) int {
	if scale <= 0 || scale == 1 {
		return native
	}
	return int(math.Round(float64(native) / scale))
}

// scaledCardView draws view at Appearance.Scale. The native window is
// scaledCardFrame; this lays the base card out at windowSize/scale and then
// scales it back. MyGo applies the transform to drawing and hit testing.
func scaledCardView(scale float64, view func(*ui.Context)) func(*ui.Context) {
	if scale <= 0 || scale == 1 {
		return view
	}
	return func(c *ui.Context) {
		w, h := c.Size()
		s := float32(scale)
		ui.Column(c.Key("appearance-scale")).Width(w/s).Height(h/s).
			TransformOrigin(0, 0).Scale(s, s).Children(func() { view(c) })
	}
}

// drawnThen is view, and after after each drawing.
func drawnThen(view func(*ui.Context), after func()) func(*ui.Context) {
	return func(c *ui.Context) {
		view(c)
		after()
	}
}
