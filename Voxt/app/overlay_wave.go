package main

// The overlay's motion (overlay.go): the recording's waveform, the working
// loader and the recording's clock.

import (
	"time"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/overlay/layout"
)

// waveDraw is what a waveform's drawing paints from: the levels' bars
// (layout.WaveBars), or the gliding ones at a time (glide, layout.WavePlay),
// and the phase the view was built at, and when.
type waveDraw struct {
	still layout.Wave
	glide func(time.Time) layout.Wave
	phase float64
	built time.Time
}

func newWaveDraw(c *ui.Context, levels []float64, glide func(time.Time) layout.Wave, phase float64) waveDraw {
	return waveDraw{still: layout.WaveBars(levels), glide: glide, phase: phase, built: c.Now()}
}

// at are the bars and phase of the frame p paints. Gliding, they are the
// bars glide gives at its time and the phase moved on as far, and it asks
// for the next refresh's frame, which paints the drawing again without
// building the view: the bars move at the display's rate while the view
// builds no more often than without them (#4574 review).
func (w waveDraw) at(p *ui.Painter) (layout.Wave, float64) {
	if w.glide == nil {
		return w.still, w.phase
	}
	now := p.Now()
	p.AnimationFrame()
	return w.glide(now), w.phase + now.Sub(w.built).Seconds()
}

// note (luojiaxuan): lightBar draws bar i of n on the light face: thinner than the dark
// face's, in the middle of its room, without the glow, and fading out over
// the three bars at either end (waveEdge).
func lightBar(p *ui.Painter, bar ui.Rect, fill ui.LinearGradient, i, n int) {
	bar.X += bar.W * 0.15
	bar.W *= 0.7
	edge := waveEdge(i, n)
	p.FillGradient(bar, ui.LinearGradient{From: fill.From.Alpha(edge), To: fill.To.Alpha(edge), Angle: fill.Angle}, bar.W/2)
}

// note (luojiaxuan): waveEdge is how strong bar i of n is: full but for the three bars at
// either end, which fade out towards the edge.
func waveEdge(i, n int) float32 {
	if e := min(i, n-1-i); e < 3 {
		return 0.35 + 0.2*float32(e)
	}
	return 1
}
