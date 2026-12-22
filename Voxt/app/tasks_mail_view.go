package main

import (
	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/icons"
)

// Keep recipient headers separate from the body, especially blind copies.
// Neither recipient names nor links inside a draft are interactive.
func taskMailCard(c *ui.Context, draft *taskMailDraft, color ui.Color, actions tasksActions) {
	taskMailContent(c, draft, color, actions, i18n.T("Email draft"))
}

func taskMailContent(c *ui.Context, draft *taskMailDraft, color ui.Color, actions tasksActions, title string) {
	t := c.Theme()
	k := tok(t)
	size := px(t, 14)
	ui.Column(c).MinWidth(0).Gap(px(t, sp1)).Padding(px(t, sp3)).Radius(px(t, radiusCard)).Background(k.Subtle).Children(func() {
		ui.Row(c.Key("header")).AlignItems(ui.Center).Gap(px(t, 6)).Children(func() {
			ui.Icon(c, icons.PenNewRound.Linear).Size(px(t, 14), px(t, 14)).TextColor(k.Text2).Shrink(0)
			ui.Text(c, title).FontSize(size).FontWeight(600).TextColor(k.Text2).MinWidth(0)
		})
		copyValue := func(c *ui.Context, tip, value string, visible bool) {
			button := iconButtonSized(c, icons.Copy, tip, 22, 13)
			if !visible && !button.Hovered() && !button.FocusVisible() {
				button.Opacity(0) // Reserve the space so hovering never reflows an address.
			}
			if button.Clicked() {
				actions.copyFeatureText(value)
			}
		}
		field := func(key, label, value, tip string, subject bool) {
			if value == "" {
				return
			}
			row := ui.Row(c.Key(key)).AlignItems(ui.Start).Gap(px(t, sp2)).MinWidth(0)
			hover := row.Hovered()
			row.Children(func() {
				ui.Text(c, label).FontSize(size).TextColor(k.Text2).Width(px(t, 48)).Shrink(0)
				text := ui.Text(c, value).MinWidth(0).Grow(1).FontSize(size).TextColor(color).Selectable()
				if subject {
					text.FontWeight(600)
				}
				copyValue(c.Key("copy-"+key), tip, value, hover)
			})
		}
		field("to", i18n.T("To"), draft.To, i18n.T("Copy recipients"), false)
		field("cc", i18n.T("Cc"), draft.CC, i18n.T("Copy Cc"), false)
		field("bcc", i18n.T("Bcc"), draft.BCC, i18n.T("Copy Bcc"), false)
		field("subject", i18n.T("Subject"), draft.Subject, i18n.T("Copy subject"), true)
		ui.Box(c).Height(1).Background(k.Line)
		if draft.Body == "" {
			ui.Text(c, i18n.T("No preview available. Check the request details before sending.")).TextColor(k.Text2)
			return
		}
		ui.Row(c.Key("message")).AlignItems(ui.Start).MinWidth(0).Gap(px(t, sp2)).Children(func() {
			ui.Text(c.Key("body"), draft.Body).Grow(1).MinWidth(0).FontSize(size).LineHeight(1.45).TextColor(color).Selectable()
			copyValue(c.Key("copy-body"), i18n.T("Copy body"), draft.Body, true)
		})
	})
}
