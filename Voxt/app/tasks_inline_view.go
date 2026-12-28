package main

import (
	"strings"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
)

func taskInlineView(c *ui.Context, parts []taskInlinePart, color ui.Color, actions tasksActions) {
	ink := ui.Hex("#1460BD")
	if c.Theme().Dark {
		ink = ui.Hex("#75ABFF")
	}
	ui.RichText(c.Key("give")).Grow(1).MinWidth(0).FontSize(14).LineHeight(1.85).TextColor(color).Selectable().Children(func() {
		for i, part := range parts {
			if part.url == "" {
				ui.Text(c.Key(i), part.text)
				continue
			}
			// Keep navigation on the same action path as source cards.
			label := part.text
			if label != part.url && !strings.HasPrefix(label, "🌐") {
				label = "🌐︎ " + label
			}
			link := ui.Link(c.Key(i), label, "").TextColor(ink).Tooltip(part.url).Label(part.url)
			link.ContextMenu(func(m *ui.Menu) {
				if m.Item(i18n.T("Copy link")).Chosen() {
					actions.copyFeatureText(part.url)
				}
			})
			if link.Clicked() {
				actions.openLink(c.Services(), part.url)
			}
		}
	})
}
