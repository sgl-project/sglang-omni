package main

// The Transcribe page's picture of when the clean-up asks the language
// model: one row per choice, the time while you speak on the left, the
// time after you stop on the right, a block for each request (light: it
// only reads; dark: it writes the answer, which is what you wait for).
// The chosen row is in the accent; what the choice does is listed under.

import (
	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
)

// strategySpeakShare is the part of a row that shows the time you speak.
const strategySpeakShare = 0.62

// strategyBlock is a request: where it starts and how wide it is, as
// shares of its phase; light only reads the text.
type strategyBlock struct {
	after      bool
	from, size float32
	light      bool
}

// strategyBlocks draws each choice (settings.CleanWhen's values).
var strategyBlocks = map[string][]strategyBlock{
	// The whole text at pauses, then pieces as turns of one conversation
	// (ramp: the earlier turns each request reads again).
	"ahead": {{from: 0.12, size: 0.06, light: true}, {from: 0.3, size: 0.08, light: true},
		{from: 0.52, size: 0.05}, {from: 0.67, size: 0.05}, {from: 0.82, size: 0.05}, {after: true, from: 0.02, size: 0.07}},
	"turns": {{from: 0.06, size: 0.09}, {from: 0.25, size: 0.13}, {from: 0.46, size: 0.08}, {from: 0.64, size: 0.12},
		{from: 0.84, size: 0.09}, {after: true, from: 0.02, size: 0.12}},
	"stop": {{after: true, from: 0.02, size: 0.72}},
}

func cleanStrategyPicture(c *ui.Context, when featureSelectViewState) {
	strategyPicture(c, "tr-clean", i18n.T("While you speak"), i18n.T("After you stop: you wait"), when, strategyBlocks, "ahead")
}

// strategyPicture draws a choice's rows under the captions of its two
// phases (the meeting page's speaker labels use it too); ramp names the
// option whose earlier requests each request reads again.
func strategyPicture(c *ui.Context, key, during, after string, when featureSelectViewState, blocks map[string][]strategyBlock, ramp string) {
	t := c.Theme()
	k := tok(t)
	label := px(t, 130)
	ui.Column(c.Key(key + "-picture")).Gap(px(t, 4)).Children(func() {
		ui.Row(c).Children(func() {
			ui.Box(c).Width(label).Shrink(0)
			ui.Row(c).Grow(1).MinWidth(0).Children(func() {
				caption(c, during).Grow(strategySpeakShare).Basis(0).MinWidth(0)
				caption(c, after).Grow(1 - strategySpeakShare).Basis(0).MinWidth(0)
			})
		})
		for _, option := range when.Options {
			chosen := option.Label == when.Value
			// The row's name is painted, not a text of its own: the choice's
			// label is the select's option, which a click by its text finds.
			ui.Box(c.Key(key + "-row-" + option.Value)).Height(px(t, 26)).Draw(func(p *ui.Painter, r ui.Rect) {
				name := k.Text3
				if chosen {
					name = k.Text
				}
				p.Text(r.X, r.Y+(r.H-px(t, fsCaption))/2-1, option.Short, px(t, fsCaption), name)
				drawStrategy(p, ui.Rect{X: r.X + label, Y: r.Y, W: r.W - label, H: r.H}, blocks[option.Value], option.Value == ramp, chosen, k)
			})
		}
		if chosen := chosenOption(when); chosen != nil {
			for i, effect := range chosen.Effects {
				ui.Row(c.Key(key + "-effect-" + string(rune('a'+i)))).Gap(px(t, 6)).Children(func() {
					caption(c, "•").Shrink(0)
					caption(c, effect).Grow(1).MinWidth(0)
				})
			}
		}
	})
}

func chosenOption(when featureSelectViewState) *featureOptionViewState {
	for i := range when.Options {
		if when.Options[i].Label == when.Value {
			return &when.Options[i]
		}
	}
	return nil
}

// drawStrategy paints one row: the time you speak shaded, the moment
// you stop dashed, the requests as blocks.
func drawStrategy(p *ui.Painter, r ui.Rect, blocks []strategyBlock, ramp, chosen bool, k *tokens) {
	speak := r.W * strategySpeakShare
	p.Fill(ui.Rect{X: r.X, Y: r.Y, W: speak, H: r.H}, k.Subtle, 0)
	dark, light := k.Text3, k.Line
	if chosen {
		dark, light = k.Accent, k.AccentSoft
	}
	h := r.H * 0.6
	y := r.Y + (r.H-h)/2
	if ramp {
		var path ui.Path
		path.MoveTo(r.X+speak*0.48, y+h).LineTo(r.X+speak+r.W*0.01, y+h).LineTo(r.X+speak+r.W*0.01, y).Close()
		p.FillPath(&path, light)
	}
	for _, b := range blocks {
		x0, w := r.X, speak
		if b.after {
			x0, w = r.X+speak, r.W-speak
		}
		col := dark
		if b.light {
			col = light
		}
		p.Fill(ui.Rect{X: x0 + w*b.from, Y: y, W: max(w*b.size, 3), H: h}, col, 3)
	}
	for dy := float32(0); dy < r.H; dy += 6 {
		p.Line(r.X+speak, r.Y+dy, r.X+speak, r.Y+min(dy+3, r.H), 1, k.Text3)
	}
}
