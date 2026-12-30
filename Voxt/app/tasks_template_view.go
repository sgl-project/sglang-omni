package main

import (
	"strconv"
	"strings"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/icons"
	"github.com/sgl-project/sglang-omni/Voxt/internal/overlay/layout"
)

func taskResultView(c *ui.Context, result *taskResult, color ui.Color, actions tasksActions) {
	k := tok(c.Theme())
	ui.Column(c.Key("result")).Grow(1).MinWidth(0).Gap(10).Children(func() {
		if result.Mail != nil {
			taskMailCard(c.Key("mail"), result, color, actions)
			return
		}
		if result.Summary != "" {
			ui.Text(c, result.Summary).FontSize(layout.CardTextSize).FontWeight(layout.CardTextWeight).TextColor(color).Selectable().MinWidth(0)
		}
		if len(result.Previews) == 1 {
			taskSourceCard(c.Key("web-preview"), result.Previews[0], actions, k, 0)
			return
		}
		if len(result.Previews) > 5 || result.Kind == "link" && len(result.Previews) > 2 {
			taskSourceRows(c, result.Previews, actions, k)
			return
		}
		if len(result.Previews) > 1 {
			taskSourceStrip(c, result.Previews, actions, k)
			return
		}
		for i, item := range result.Items {
			if i > 0 {
				ui.Box(c).Height(hairline).Background(k.Line)
			}
			ui.Column(c.Key(i)).Gap(4).Children(func() {
				text := func(s string, size float32, ink ui.Color) ui.Element {
					return ui.Text(c, s).FontSize(size).TextColor(ink).MinWidth(0).Selectable()
				}
				const iconSize = 16
				var inset float32
				switch result.Kind {
				case "weather":
					text(item.Title, fsSection, color).FontWeight(600)
					ui.Row(c).Gap(sp2).AlignItems(ui.Center).Wrap().Children(func() {
						ui.Row(c).Gap(sp2).AlignItems(ui.Center).MinWidth(0).Children(func() {
							text(item.Symbol, 27, color).Shrink(0)
							text(item.Value, 28, color).FontWeight(600)
						})
						text(item.Extra, 14, color)
					})
				case "number":
					text(item.Title, 14, k.Text2)
					text(item.Value, 26, color).FontWeight(600)
				case "place":
					inset = iconSize + sp2
					ui.Row(c).Gap(sp2).AlignItems(ui.Center).Children(func() {
						ui.Icon(c, icons.MapPoint.Bold).Size(iconSize, iconSize).TextColor(k.Accent).Shrink(0)
						text(item.Title, 16, color).FontWeight(600).Grow(1)
					})
					ui.Row(c).Margin(0, 0, 0, inset).Gap(sp2).AlignItems(ui.Center).Wrap().Children(func() {
						text(item.Value, 19, color).FontWeight(600)
						if item.Extra != "" {
							text(item.Extra, 14, k.Text2)
						}
					})
				case "event":
					inset = 13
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
				case "check":
					inset = iconSize + sp2
					icon, ink := icons.CheckCircle.Bold, k.Success
					switch item.Symbol {
					case "❌":
						icon, ink = icons.CloseCircle.Bold, k.Danger
					case "⏳":
						icon, ink = icons.Refresh.Linear, k.Warning
					}
					ui.Row(c).Gap(sp2).AlignItems(ui.Center).Children(func() {
						ui.Icon(c, icon).Size(iconSize, iconSize).TextColor(ink).Shrink(0)
						text(item.Title, 14, color).Grow(1).FontWeight(600)
					})
					ui.Row(c).Margin(0, 0, 0, inset).Gap(sp2).Wrap().Children(func() {
						text(item.Value, 13, ink).FontWeight(600)
						if item.Extra != "" {
							text(item.Extra, 13, k.Text2)
						}
					})
				}
				if item.Extra != "" && result.Kind == "number" {
					text(item.Extra, 14, color)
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

func taskCopyLink(c *ui.Context, url string, actions tasksActions) {
	if iconButtonSized(c.Key("copy-link"), icons.Copy, i18n.T("Copy link"), 24, 14).Clicked() {
		actions.copyFeatureText(url)
	}
}

func taskSourceButton(c *ui.Context, p *taskSourcePreview, actions tasksActions) ui.Element {
	card := ui.ButtonBase(c).Role(ui.RoleLink).Label(p.URL).Tooltip(p.URL).Cursor(ui.CursorPointer)
	card.ContextMenu(func(m *ui.Menu) {
		if m.Item(i18n.T("Copy")).Chosen() {
			actions.copyFeatureText(p.URL)
		}
	})
	if card.Clicked() {
		actions.openLink(c.Services(), p.URL)
	}
	return card
}

func taskSourceRows(c *ui.Context, links []*taskSourcePreview, actions tasksActions, k *tokens) {
	ui.Column(c.Key("source-list")).MinWidth(0).Children(func() {
		for i, p := range links {
			if i > 0 {
				ui.Box(c).Height(1).Background(k.Line)
			}
			row := taskSourceButton(c.Key(i), p, actions).Padding(8, 4).Gap(8).Radius(6)
			if row.Hovered() || row.Focused() {
				row.Background(k.Hover)
			}
			row.Children(func() {
				if p.VideoID != "" {
					taskWebVideoThumbnail(c.Key("thumb"), p.VideoID, actions, k, true)
				} else {
					ui.Text(c, strconv.Itoa(i+1)).FontSize(12).TextColor(k.Text2).Width(23).Shrink(0)
				}
				ui.Column(c).Grow(1).MinWidth(0).Gap(3).Children(func() {
					ui.Text(c, taskSourceTitle(p, actions)).FontSize(14).FontWeight(600).TextColor(k.Text).MinWidth(0)
					if p.Summary != "" {
						ui.Text(c, p.Summary).FontSize(13).TextColor(k.Text2)
					}
					ui.Row(c).Gap(6).AlignItems(ui.Center).Children(func() {
						if p.Reference != "" {
							ui.Text(c, p.Reference).FontSize(12).FontWeight(600).TextColor(k.AccentInk).Shrink(0)
						}
						ui.Text(c, p.Host+p.Path).FontSize(12).TextColor(k.Text2).SingleLine().Ellipsis("…").MinWidth(0).Grow(1)
					})
				})
				taskCopyLink(c, p.URL, actions)
				ui.Icon(c, icons.SquareArrowRightUp.Linear).Size(14, 14).TextColor(k.Text2).Shrink(0)
			})
		}
	})
}

func taskSourceTitle(p *taskSourcePreview, actions tasksActions) string {
	if p.VideoID != "" && p.Title == p.VideoID {
		if strings.HasPrefix(p.VideoID, "bilibili:") {
			if title := actions.taskVideoTitle(p.VideoID); title != "" {
				return title
			}
			return i18n.T("Bilibili video") + " · " + strings.TrimPrefix(p.VideoID, "bilibili:")
		}
		return i18n.T("YouTube video") + " · " + p.VideoID
	}
	return p.Title
}

type taskCoverBitmap = ui.Bitmap

var newTaskCoverBitmap = ui.NewBitmap

// The cache lookup is memory-only. Only the dedicated button contacts
// the video host. Selecting the rest of the card opens the original link.
func taskWebVideoThumbnail(c *ui.Context, id string, actions tasksActions, k *tokens, compact bool) {
	bitmap, loading := actions.taskVideoCover(id)
	taskVideoFace(c, bitmap, k, compact, loading, func() { actions.loadTaskVideoCover(id) })
}

func taskVideoFace(c *ui.Context, bitmap *taskCoverBitmap, k *tokens, compact, loading bool, load func()) {
	face := ui.Box(c).Background(k.Fill).Radius(8).Center().Shrink(0)
	size := float32(28)
	if compact {
		face.Size(64, 36)
		size = 24
	} else {
		face.Size(104, 60)
	}
	face.Children(func() {
		if bitmap == nil {
			label := i18n.T("Load thumbnail")
			if loading {
				label = i18n.T("Loading thumbnail…")
			}
			button := ui.ButtonBase(c.Key("thumb-load")).Absolute().Fill().Center().Label(label).Tooltip(label).Radius(8).Disabled(loading)
			if button.Hovered() {
				button.Background(k.Hover)
			}
			if button.Clicked() && !loading {
				load()
			}
			button.Children(func() {
				ui.Column(c).Center().Gap(3).Children(func() {
					ui.Icon(c, icons.Play.Bold).Size(17, 17).TextColor(k.AccentInk)
					if !compact {
						ui.Text(c, label).FontSize(10).TextColor(k.Text2).SingleLine().Ellipsis("…").MaxWidth(98)
					}
				})
			})
			return
		}
		ui.Image(c.Key("cover"), bitmap).Absolute().Fill().Fit(ui.Cover).Radius(8)
		ui.Box(c.Key("play")).Size(size, size).Center().Radius(size / 2).Background(k.Ink(.88)).Children(func() {
			ui.Icon(c, icons.Play.Bold).Size(size/2, size/2).TextColor(k.PopWindow)
		})
	})
}

func taskVideoCard(c *ui.Context, p *taskSourcePreview, actions tasksActions, k *tokens, width float32) {
	card := taskSourceButton(c, p, actions).Radius(12).Border(1, k.Line).Padding(9).Gap(10).AlignItems(ui.Center).Background(k.Subtle).MinWidth(0)
	if width > 0 {
		card.Width(width)
	} else {
		card.Grow(1)
	}
	if card.Hovered() || card.Focused() {
		card.Background(k.Hover).Border(1, k.Accent)
	}
	card.Children(func() {
		taskWebVideoThumbnail(c.Key("thumb"), p.VideoID, actions, k, width > 0 && width < 300)
		ui.Column(c).Grow(1).MinWidth(0).Gap(4).Children(func() {
			ui.Text(c, taskSourceTitle(p, actions)).FontSize(14).FontWeight(600).TextColor(k.Text).MinWidth(0)
			ui.Row(c).AlignItems(ui.Center).Gap(4).Children(func() {
				ui.Text(c, p.URL).FontSize(12).TextColor(k.Text2).MinWidth(0).Grow(1).SingleLine().Ellipsis("…").Tooltip(p.URL)
				taskCopyLink(c, p.URL, actions)
			})
			if p.Summary != "" {
				ui.Text(c, p.Summary).FontSize(12).TextColor(k.Text2).MinWidth(0)
			}
		})
	})
}

func taskSourceCard(c *ui.Context, p *taskSourcePreview, actions tasksActions, k *tokens, width float32) {
	if p.VideoID != "" {
		taskVideoCard(c, p, actions, k, width)
		return
	}
	card := taskSourceButton(c, p, actions).Radius(12).Border(1, k.Line).Padding(12, 14).Background(k.Subtle)
	if width > 0 {
		card.Width(width).AlignItems(ui.Start)
	}
	if card.Hovered() || card.Focused() {
		card.Background(k.Hover).Border(1, k.Accent)
	}
	card.Children(func() {
		ui.Column(c).MinWidth(0).Grow(1).Gap(6).Children(func() {
			ui.Row(c).Gap(7).AlignItems(ui.Center).Children(func() {
				ui.Icon(c, icons.Global.Linear).Size(15, 15).TextColor(k.Text2).Shrink(0)
				ui.Text(c, p.Host).FontSize(12).TextColor(k.Text2).Grow(1).MinWidth(0).SingleLine().Ellipsis("…")
				taskCopyLink(c, p.URL, actions)
				ui.Icon(c, icons.SquareArrowRightUp.Linear).Size(15, 15).TextColor(k.Text2).Shrink(0)
			})
			if p.Reference != "" && width == 0 {
				ui.Text(c, p.Reference).FontSize(13).FontWeight(600).TextColor(k.AccentInk)
			}
			title := ui.Text(c, taskSourceTitle(p, actions)).FontSize(16).FontWeight(600).TextColor(k.Text).MinWidth(0)
			if width > 0 {
				title.FontSize(15)
			}
			if p.Summary != "" {
				if len(p.status) > 0 {
					for _, field := range p.status {
						ui.Text(c, field).FontSize(13).TextColor(k.Text).MinWidth(0).Selectable()
					}
				} else {
					ui.Text(c, p.Summary).FontSize(13).TextColor(k.Text2).MinWidth(0)
				}
			}
			if width > 0 && p.Reference != "" {
				ui.Text(c, p.Reference).FontSize(13).FontWeight(600).TextColor(k.AccentInk)
			} else if p.Path != "" && p.Path != "/" {
				ui.Text(c, p.Path).FontSize(12).TextColor(k.Text2).SingleLine().Ellipsis("…").MinWidth(0)
			}
		})
	})
}

func taskSourceStrip(c *ui.Context, links []*taskSourcePreview, actions tasksActions, k *tokens) {
	const gap = 10
	group := ui.Column(c.Key(links[0].URL)).MinWidth(0).Gap(5)
	scroll := ui.Local(group, "offset", func() ui.ScrollState { return ui.ScrollState{} })
	available := group.Bounds().W
	width := max(float32(168), available-32)
	if available >= 420 {
		width = (available - gap) / 2
	}
	width = min(width, 320)
	step := width + gap
	group.Children(func() {
		if scroll.MaxX > 0 {
			ui.Row(c.Key("controls")).AlignItems(ui.Center).Gap(4).Children(func() {
				ui.Text(c, i18n.T("%d links", len(links))).FontSize(12).TextColor(k.Text2)
				ui.Spacer(c)
				if iconButtonSized(c.Key("back"), icons.AltArrowLeft, i18n.T("Previous link"), 24, 15).Disabled(scroll.X <= 0).Clicked() {
					scroll.X = max(float32(0), scroll.X-step)
					c.Invalidate()
				}
				if iconButtonSized(c.Key("next"), icons.AltArrowRight, i18n.T("Next link"), 24, 15).Disabled(scroll.X >= scroll.MaxX).Clicked() {
					scroll.X = min(scroll.MaxX, scroll.X+step)
					c.Invalidate()
				}
			})
		}
		ui.ScrollHorizontal(c.Key("sources")).MinWidth(0).Padding(0, 0, 8, 0).Shrink(0).TrackScroll(scroll).Gap(gap).AlignItems(ui.Stretch).Children(func() {
			for i, p := range links {
				taskSourceCard(c.Key(i), p, actions, k, width)
			}
		})
	})
}
