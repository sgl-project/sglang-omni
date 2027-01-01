package main

// Share's first window: the six insights cards small, three by two, to
// choose the one to share. The chosen one opens large, with what to do
// with it (insights_deck.go).

import (
	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
)

const (
	insightsPickScale   = .36
	insightsPickW       = insightsCardW * insightsPickScale
	insightsPickH       = insightsCardH * insightsPickScale
	insightsPickGap     = 16
	insightsPickPad     = 24
	insightsPickTitle   = 40
	insightsPickColumns = 3
	insightsPickerW     = insightsPickColumns*insightsPickW + (insightsPickColumns-1)*insightsPickGap + 2*insightsPickPad
	insightsPickerH     = insightsPickTitle + 2*insightsPickH + insightsPickGap + 2*insightsPickPad
)

func insightsPickerDialog(c *ui.Context, state *insightsPickerViewState, actions insightsActions) {
	open := true
	k := tok(c.Theme())
	s := shareFit(c, insightsPickerW, insightsPickerH)
	modal(c.Key("insights-picker"), &open, func() {
		ui.Box(c.Key("picker-fit")).Size(insightsPickerW*s, insightsPickerH*s).Children(func() {
			ui.Column(c.Key("picker")).Absolute().Left(0).Top(0).Size(insightsPickerW, insightsPickerH).TransformOrigin(0, 0).Scale(s, s).
				Padding(insightsPickPad).Children(func() {
				ui.Row(c.Key("title")).Height(insightsPickTitle).AlignItems(ui.Start).Shrink(0).Children(func() {
					ui.Text(c, i18n.T("Choose a card to share")).FontSize(17).FontWeight(600).TextColor(k.Text).SingleLine()
				})
				ui.Row(c.Key("cards")).Wrap().Gap(insightsPickGap).Children(func() {
					for i := range state.Faces {
						if insightsPick(c.Key(i), &state.Faces[i]).Clicked() {
							actions.pickInsightsShare(i)
						}
					}
				})
			})
		})
	}).Padding(0).Background(k.Bg).Radius(insightsDeckR * s)
	if !open {
		actions.closeInsightsShare()
	}
}

// insightsPick is a card small, growing a little under the pointer.
func insightsPick(c *ui.Context, face *insightsFaceViewState) ui.Element {
	b := ui.ButtonBase(c).Size(insightsPickW, insightsPickH).Radius(shareCardRadius*insightsPickScale).Shrink(0).
		Label(face.Title).Shadow(0, 4, 12, -4, ui.RGBA(20, 16, 40, .28))
	hot := float32(0)
	if b.Hovered() || b.FocusVisible() {
		hot = 1
	}
	grow := 1 + .03*b.AnimateTo("hot", hot, ui.Snappy)
	return b.Scale(grow, grow).Children(func() {
		ui.Box(c.Key("face")).Absolute().Left(0).Top(0).Size(insightsCardW, insightsCardH).TransformOrigin(0, 0).
			Scale(insightsPickScale, insightsPickScale).Children(func() { insightsCardFace(c, face, insightsSettled, true) })
	})
}
