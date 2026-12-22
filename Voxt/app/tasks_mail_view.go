package main

import (
	"strings"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/icons"
)

// Keep recipient headers separate from the body, especially blind copies.
// Neither recipient names nor links inside a draft are interactive.
func taskMailCard(c *ui.Context, draft *taskMailDraft, color ui.Color, actions tasksActions) {
	t := c.Theme()
	k := tok(t)
	ui.Column(c).MinWidth(0).Gap(px(t, sp2)).Padding(px(t, sp3)).Radius(px(t, radiusCard)).Background(k.Subtle).Children(func() {
		ui.Row(c.Key("header")).AlignItems(ui.Center).Gap(px(t, 6)).Children(func() {
			ui.Icon(c, icons.PenNewRound.Linear).Size(px(t, 14), px(t, 14)).TextColor(k.Text2).Shrink(0)
			ui.Text(c, i18n.T("Email draft")).FontSize(px(t, fsCaption)).FontWeight(600).TextColor(k.Text2).MinWidth(0)
		})
		field := func(key, label, value string, subject bool) {
			if value == "" {
				return
			}
			ui.Row(c.Key(key)).AlignItems(ui.Start).Gap(px(t, sp2)).MinWidth(0).Children(func() {
				ui.Text(c, label).FontSize(px(t, fsCaption)).TextColor(k.Text2).Width(px(t, 48)).Shrink(0)
				text := ui.Text(c, value).MinWidth(0).Grow(1).FontSize(px(t, fsBody)).TextColor(color).Selectable()
				if subject {
					text.FontSize(px(t, fsSection)).FontWeight(600)
				}
			})
		}
		field("to", i18n.T("To"), draft.To, false)
		field("cc", i18n.T("Cc"), draft.CC, false)
		field("bcc", i18n.T("Bcc"), draft.BCC, false)
		field("subject", i18n.T("Subject"), draft.Subject, true)
		ui.Box(c).Height(1).Background(k.Line)
		ui.Text(c.Key("body"), draft.Body).MinWidth(0).FontSize(px(t, 14)).LineHeight(1.45).TextColor(color).Selectable()
		ui.Row(c.Key("copy")).Wrap().Gap(px(t, sp1)).Children(func() {
			if quietButton(c.Key("copy-body"), icons.Copy, i18n.T("Copy body")).Clicked() {
				actions.copyFeatureText(draft.Body)
			}
			if quietButton(c.Key("copy-subject"), icons.Copy, i18n.T("Copy subject")).Clicked() {
				actions.copyFeatureText(draft.Subject)
			}
			if quietButton(c.Key("copy-draft"), icons.Copy, i18n.T("Copy draft")).Clicked() {
				actions.copyFeatureText(taskMailCopy(draft))
			}
		})
	})
}

func taskMailCopy(draft *taskMailDraft) string {
	headers := []string{"To: " + draft.To}
	if draft.CC != "" {
		headers = append(headers, "Cc: "+draft.CC)
	}
	if draft.BCC != "" {
		headers = append(headers, "Bcc: "+draft.BCC)
	}
	headers = append(headers, "Subject: "+draft.Subject)
	return strings.Join(headers, "\n") + "\n\n" + draft.Body
}
