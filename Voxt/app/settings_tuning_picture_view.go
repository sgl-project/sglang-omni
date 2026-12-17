package main

// Draws a tuning group's picture (settings_tuning_picture.go): a bar for
// each example, its name on the left, its note under it. Light blocks run
// while you speak, dark ones are what you wait for or the joining step.

import (
	"github.com/egoist/mygo/ui"
)

func tuningPictureView(c *ui.Context, key string, bars []tuningBarViewState) {
	if len(bars) == 0 {
		return
	}
	t := c.Theme()
	k := tok(t)
	label := px(t, 190)
	ui.Column(c.Key(key)).Gap(px(t, 2)).Children(func() {
		for i, bar := range bars {
			lanes := max(bar.Lanes, 1)
			ui.Box(c.Key(key + "-" + string(rune('a'+i)))).Height(max(px(t, 26), px(t, 9)*float32(lanes))).Draw(func(p *ui.Painter, r ui.Rect) {
				p.Text(r.X, r.Y+(r.H-px(t, fsCaption))/2-1, bar.Label, px(t, fsCaption), k.Text3)
				drawTuningBar(p, ui.Rect{X: r.X + label, Y: r.Y, W: r.W - label, H: r.H}, bar, lanes, k)
			})
			ui.Row(c).Children(func() {
				ui.Box(c).Width(label).Shrink(0)
				caption(c, bar.Note).Grow(1).MinWidth(0)
			})
		}
	})
}

func drawTuningBar(p *ui.Painter, r ui.Rect, bar tuningBarViewState, lanes int, k *tokens) {
	p.Fill(r, k.Subtle, 3)
	laneH := r.H / float32(lanes)
	for _, b := range bar.Blocks {
		col := k.AccentSoft
		if b.Dark {
			col = k.Accent
		}
		h := laneH - 2
		if b.Height > 0 {
			h = (laneH - 2) * float32(b.Height)
		}
		y := r.Y + laneH*float32(b.Lane+1) - 1 - h
		p.Fill(ui.Rect{X: r.X + r.W*float32(b.From) + 1, Y: y, W: max(r.W*float32(b.Size)-2, 2), H: h}, col, 2)
	}
	if bar.Mark > 0 {
		x := r.X + r.W*float32(bar.Mark)
		for dy := float32(0); dy < r.H; dy += 6 {
			p.Line(x, r.Y+dy, x, r.Y+min(dy+3, r.H), 1, k.Text3)
		}
	}
}
