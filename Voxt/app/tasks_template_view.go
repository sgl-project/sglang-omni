package main

import (
	"strconv"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/icons"
)

func taskResultView(c *ui.Context, result *taskResult, color ui.Color, actions tasksActions) {
	k := tok(c.Theme())
	ui.Column(c.Key("result")).Grow(1).MinWidth(0).Gap(10).Children(func() {
		for i, item := range result.Items {
			if i > 0 {
				ui.Box(c).Height(1).Background(k.Line)
			}
			ui.Column(c.Key(i)).Gap(4).Children(func() {
				text := func(s string, size float32, ink ui.Color) ui.Element {
					return ui.Text(c, s).FontSize(size).TextColor(ink).MinWidth(0).Selectable()
				}
				switch result.Kind {
				case "weather":
					text(item.Title, 14, k.Text2)
					ui.Row(c).Gap(9).AlignItems(ui.Center).Children(func() {
						text(item.Symbol, 27, color).Shrink(0)
						text(item.Value, 28, color).FontWeight(600)
						text(item.Extra, 14, color)
					})
				case "number":
					text(item.Title, 14, k.Text2)
					text(item.Value, 26, color).FontWeight(600)
				case "place":
					ui.Row(c).Gap(6).AlignItems(ui.Center).Children(func() {
						ui.Icon(c, icons.Compass.Linear).Size(17, 17).TextColor(k.Accent).Shrink(0)
						text(item.Title, 16, color).FontWeight(600).Grow(1)
					})
					ui.Row(c).Gap(9).AlignItems(ui.Center).Wrap().Children(func() {
						text(item.Value, 19, color).FontWeight(600)
						if item.Extra != "" {
							text(item.Extra, 14, k.Text2)
						}
					})
				case "event":
					ui.Row(c).Gap(10).Children(func() {
						ui.Box(c).Width(3).AlignSelf(ui.Stretch).Radius(2).Background(k.Accent)
						ui.Column(c).Gap(3).Grow(1).MinWidth(0).Children(func() {
							text(item.Value, 13, k.AccentInk).FontWeight(600)
							text(item.Title, 16, color).FontWeight(600)
							if item.Extra != "" {
								text(item.Extra, 13, k.Text2)
							}
						})
					})
				case "search":
					ui.Row(c).Gap(8).AlignItems(ui.Start).Children(func() {
						text(strconv.Itoa(i+1), 14, k.Text2).Width(14).Shrink(0)
						text(item.Title, 15, color).FontWeight(600).Grow(1)
					})
				}
				if item.Extra != "" && result.Kind == "number" {
					text(item.Extra, 14, color)
				}
				var inset float32
				if result.Kind == "search" {
					inset = 22
				} else if result.Kind == "event" {
					inset = 13
				}
				if item.Detail != "" {
					text(item.Detail, 13, k.Text2).Margin(0, 0, 0, inset)
				}
				if item.Source != "" {
					ui.Link(c.Key("source"), item.Source, item.Source).Margin(0, 0, 0, inset).FontSize(12.5).MinWidth(0).SingleLine().Ellipsis("…").Tooltip(item.Source).ContextMenu(func(m *ui.Menu) {
						if m.Item(i18n.T("Copy")).Chosen() {
							actions.copyFeatureText(item.Source)
						}
					})
				}
			})
		}
	})
}
