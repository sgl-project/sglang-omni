package main

// The overlay's motion (overlay.go): the recording's waveform, the working
// loader and the recording's clock.

import (
	"time"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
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

// waveform draws the input levels as 16 rounded bars, newest on the
// right, in the waveform's slot (layout.WaveSlotW, layout.RowH), centred (Voxt's):
// smoothed (layout.WaveBars, or gliding: waveDraw), and, where it is quiet,
// breathing a little about their least height while look moves. Dim until
// the first audio.
func waveform(c *ui.Context, levels []float64, heard bool, look pillLook) {
	wave := newWaveDraw(c, levels, look.wave, look.phase)
	// note (luojiaxuan): Voxt's fill: the mark (white on the dark face), 98 % at the top to
	// 80 % at the bottom.
	mark := tok(c.Theme()).OverlayMark
	fill := ui.LinearGradient{From: mark.Alpha(0.98), To: mark.Alpha(0.8), Angle: 180}
	if !heard {
		fill.From, fill.To = ovInk(c, 0.34), ovInk(c, 0.28)
	}
	light := ovLight(c)
	ui.Row(c.Key("ov-wave")).Width(layout.WaveSlotW).Height(layout.RowH).Shrink(0).Center().Children(func() {
		ui.Box(c).Width(layout.WaveW).Height(layout.RowH).Shrink(0).Label(i18n.T("Input level")).Draw(func(p *ui.Painter, r ui.Rect) {
			bars, phase := wave.at(p)
			for i, v := range bars {
				h := layout.WaveBarMinH + (layout.WaveBarMaxH-layout.WaveBarMinH)*float32(v)
				if look.motion {
					h += float32(layout.WaveIdle(i, v, phase))
				}
				bar := ui.Rect{X: r.X + float32(i)*(layout.WaveBarW+layout.WaveBarGap), Y: r.Y + (r.H-h)/2, W: layout.WaveBarW, H: h}
				if light {
					lightBar(p, bar, fill, i, len(bars))
					continue
				}
				if g := layout.WaveGlow(v); g > 0 && heard {
					p.Shadow(bar, layout.WaveBarR, 0, 0, 3, 0, mark.Alpha(float32(g)))
				}
				p.FillGradient(bar, fill, layout.WaveBarR)
			}
		})
	})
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

// overlayLoader is the working pill's loader in the waveform's place,
// centred in its slot: five dots of 5, 4 apart, that swell and brighten
// in turn (Voxt's: 1.2 s, 0.12 s apart); still, all half bright, without
// motion. w is the slot's width, 0 for just the dots.
func overlayLoader(c *ui.Context, label string, look pillLook, w float32) {
	row := ui.Row(c.Key("ov-loader")).Height(layout.RowH).Shrink(0).Gap(4).AlignItems(ui.Center).Justify(ui.Center)
	if w > 0 {
		row.Width(w)
	}
	row.Label(label).Children(func() {
		for i := range 5 {
			scale, alpha := 1.0, 0.7
			if look.motion {
				scale, alpha = layout.LoaderDot(look.phase - float64(i)*0.12)
			}
			d := float32(5 * scale)
			dot := ovInk(c, float32(alpha))
			if ovLight(c) {
				// note (luojiaxuan): The light face's dots are its marks' colour.
				dot = tok(c.Theme()).OverlayMark.Alpha(float32(alpha))
			}
			ui.Box(c).Size(d, d).Radius(d / 2).Background(dot).Shrink(0)
		}
	})
}
