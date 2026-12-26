package main

// The preview in a feature's settings: what you say, and what comes of it
// with After you speak as it is set.

import (
	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
)

// featureCardSetting is the switch the preview below it follows.
func featureCardSetting(c *ui.Context, state *featureViewState, actions featureActions) {
	card := state.Prompt.Card.Show
	title, note := i18n.T("Show the result in a card"), i18n.T("Review the result before inserting it. When off, Voxt types at the cursor. If text is selected, choose Replace in the card.")
	if state.Feature == "rewrite" {
		note = i18n.T("Review the result before inserting it. When off, Voxt tries to replace selected text or type at the cursor. If it can’t, the result stays in the card.")
	}
	settingRow(c, state.Prefix+"-card", title, note, func() {
		if toggle(c.Key(state.Prefix+"-card-switch"), &card).Label(title).Changed() {
			actions.setFeatureCard(state.Feature, card)
		}
	})
}

func featurePreview(c *ui.Context, state *featureViewState) {
	t := c.Theme()
	k := tok(t)
	from, to := i18n.T("For example, you say"), i18n.T("Typed where your cursor is")
	if state.Feature == "rewrite" {
		from, to = i18n.T("For example, you select and say"), i18n.T("Replaces what you selected")
	}
	card := state.Prompt.Card.Show
	if card {
		to = i18n.T("Shown to you first. Nothing is inserted until you choose")
	}
	ui.Column(c.Key(state.Prefix + "-preview")).Shrink(0).Children(func() {
		groupTitle(c, i18n.T("Preview"), nil)
		groupCard(c).Padding(px(t, sp4), px(t, 18)).Children(func() {
			ui.Row(c).Gap(px(t, 10)).AlignItems(ui.Stretch).Children(func() {
				side := func(key, label string, grow float32, body func()) {
					ui.Column(c.Key(key)).Grow(grow).Basis(0).MinWidth(0).Gap(px(t, 6)).Children(func() {
						ui.Text(c, label).FontSize(px(t, 11.5)).TextColor(k.Text2).Margin(0, 0, 0, px(t, 2))
						body()
					})
				}
				side("from", from, 1, func() {
					ui.Column(c).Padding(px(t, 10), px(t, sp3)).Radius(px(t, 14)).Background(k.Ink(.08)).MinHeight(px(t, 44)).Justify(ui.Center).Children(func() {
						ui.Text(c, state.Demo.From).LineHeight(1.5)
					})
				})
				ui.Text(c, "→").FontSize(px(t, 17)).TextColor(k.Ink(.35)).AlignSelf(ui.Center).Shrink(0)
				side("to", to, 1.2, func() { featurePreviewWindow(c, state.Demo.To, card) })
			})
		})
	})
}

// featurePreviewWindow is the app you speak in: the text typed in it, or
// shown in a card over it first.
func featurePreviewWindow(c *ui.Context, text string, card bool) {
	t := c.Theme()
	k := tok(t)
	ui.Column(c).Padding(px(t, 9), px(t, sp3), px(t, sp3)).Gap(px(t, 8)).Radius(px(t, 9)).Background(k.Shade(.25)).Border(hairline, k.Ink(.1)).MinHeight(px(t, 84)).Children(func() {
		ui.Row(c).Gap(px(t, 4)).Children(func() {
			for i := range 3 {
				ui.Box(c.Key(i)).Size(px(t, 7), px(t, 7)).Radius(px(t, 3.5)).Background(k.Ink(.16))
			}
		})
		if !card {
			ui.RichText(c.Key("typed"), ui.Span{Text: text}, ui.Span{Text: "\u2009|", Color: k.Accent}).Label(text).LineHeight(1.5).Transition(ui.ElementTransition{Duration: previewMove, Colors: true, Enter: &ui.Motion{}})
			return
		}
		ui.Box(c.Key("caret")).Size(px(t, 1.5), px(t, 15)).Background(k.Accent).Shrink(0)
		ui.Column(c.Key("card")).Padding(px(t, 9), px(t, 11)).Gap(px(t, 8)).Radius(px(t, 9)).Background(k.Raised).Border(hairline, k.Ink(.12)).Shadow(0, 8, 20, 0, k.Shade(.45)).
			Transition(ui.ElementTransition{Duration: previewMove, Colors: true, Enter: &ui.Motion{Y: 6}}).Children(func() {
			ui.Text(c, text).LineHeight(1.5)
			ui.Row(c).Gap(px(t, 6)).Children(func() { // a picture of the card's buttons
				for i, name := range []string{i18n.T("Insert"), i18n.T("Copy")} {
					fill, ink := k.Accent, k.OnAccent
					if i > 0 {
						fill, ink = k.Fill, k.Text
					}
					ui.Row(c.Key(i)).Height(px(t, 22)).Padding(0, px(t, 10)).Radius(px(t, radiusControl)).Background(fill).AlignItems(ui.Center).Children(func() {
						ui.Text(c, name).FontSize(px(t, fsCaption)).TextColor(ink).SingleLine()
					})
				}
			})
		})
	})
}
