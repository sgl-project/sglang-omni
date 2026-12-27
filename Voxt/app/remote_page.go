package main

// The Language models section in Settings (/settings/language-models;
// /language-models before) and the remote service cards shared with the
// Speech models section. Rendering depends only on view state,
// actions, local widget state and the UI kit.

import (
	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/icons"
	"strconv"
)

func remoteSettingsView(c *ui.Context, state *remoteViewState, actions remoteActions, local *remoteLocalUI, width float32) {
	if state.BackBar != nil {
		notice(c, "ob-back", noticeInfo, state.BackBar.Text, "", func() {
			if ui.Button(c.Key("ob-back-open"), i18n.T("Back to the setup guide")).Clicked() {
				actions.openOnboarding()
			}
		}, actions.dismissOnboardingBack)
	}
	if state.TaskModelHint != "" {
		caption(c, state.TaskModelHint)
	}
	remoteProviderCards(c, &state.Cards, actions, width)
}

// settingsSectionWidth is the width of a Settings section's content: the
// page less the column of sections.
func settingsSectionWidth(c *ui.Context) float32 {
	t := c.Theme()
	w, _ := c.Size()
	side := px(t, sidebarWidth)
	if w < px(t, autoRailWidth) {
		side = px(t, railWidth)
	}
	return min(px(t, settingsContentMaxW), w-side-min(px(t, settingsNavW), w*0.24)-2*px(t, pagePadX))
}

// remoteProviderCards lists configured services first, then loopback and
// online services. Card width and grid layout stay on the UI side.
func remoteProviderCards(c *ui.Context, state *remoteCardsViewState, actions remoteCardsActions, width float32) {
	t := c.Theme()
	room := width - 1
	// Cards at least 260 wide, in as many columns as the section fits.
	cols := max(1, int((room+px(t, sp3))/(px(t, 260)+px(t, sp3))))
	cardWidth := (room - px(t, sp3)*float32(cols-1)) / float32(cols)
	for _, group := range state.Groups {
		groupTitle(c, group.Title, nil)
		if group.Caption != "" {
			caption(c, group.Caption)
		}
		ui.Row(c.Key(group.Key)).Wrap().Gap(px(t, sp3)).AlignItems(ui.Start).Children(func() {
			for _, card := range group.Cards {
				remoteProviderCard(c, card, actions, cardWidth)
			}
		})
	}
	if state.AddCustom && ui.Button(c.Key("remote-add-custom"), i18n.T("Add another custom service")).AlignSelf(ui.Start).Clicked() {
		actions.addCustomProvider()
	}
}

func remoteDotColor(c *ui.Context, status string) ui.Color {
	colors := tok(c.Theme())
	switch status {
	case remoteStatusWarning:
		return colors.Warning
	case remoteStatusDanger:
		return colors.Danger
	case remoteStatusSuccess:
		return colors.Success
	}
	return colors.Ink(.30)
}

func remoteKeyColor(c *ui.Context, status string) ui.Color {
	colors := tok(c.Theme())
	switch status {
	case remoteStatusWarning:
		return colors.Warning
	case "muted":
		return colors.Text3
	}
	return colors.Text2
}

// remoteProviderCard is one service's display and its open/test intents.
func remoteProviderCard(c *ui.Context, state remoteProviderCardState, actions remoteCardsActions, width float32) {
	t := c.Theme()
	colors := tok(t)
	button := ui.ButtonBase(c.Key("remote-card-"+state.Account)).Width(width).Padding(px(t, sp3), px(t, sp4)).Radius(px(t, radiusCard)).Border(hairline, colors.PopLine).
		Label(state.Name).Tooltip(i18n.T("Set up %s", state.Name)).AlignItems(ui.Stretch).Shrink(0).
		Role(ui.RoleGroup)
	if button.Hovered() {
		button.Background(colors.Subtle)
	}
	keyRow := func() {
		ui.Row(c).Gap(px(t, sp1)).AlignItems(ui.Center).Height(px(t, 30)).Children(func() {
			ui.Icon(c, icons.KeyMinimalisticSquare.Linear).Size(px(t, 14), px(t, 14)).TextColor(remoteKeyColor(c, state.KeyStatus)).Shrink(0)
			ui.Text(c, state.KeyText).FontSize(px(t, fsCaption)).TextColor(remoteKeyColor(c, state.KeyStatus)).SingleLine().Ellipsis("…").MinWidth(0).Grow(1)
			if state.Missing == "" {
				if state.Test != nil {
					remoteTestStatus(c, *state.Test, false)
				}
				if ghostButton(c.Key("remote-test-"+state.Account), i18n.T("Test")).Label(i18n.T("Test %s", state.Name)).Shrink(0).Disabled(state.TestDisabled).Clicked() {
					actions.testRemoteProvider(state.Kind, state.ID)
				}
				if ghostButton(c.Key("remote-assign-"+state.Account), i18n.T("Apply to")).Label(i18n.T("Apply %s to features", state.Name)).Shrink(0).Clicked() {
					actions.openModelAssignment(state.Kind, state.ID)
				}
			} else if ghostButton(c.Key("remote-complete-"+state.Account), i18n.T("Complete setup")).Label(i18n.T("Complete setup of %s", state.Name)).Clicked() {
				actions.openRemoteProvider(state.Kind, state.ID)
			}
		})
	}
	button.Children(func() {
		if state.Kind == "asr" {
			ui.Column(c).Gap(px(t, sp2)).Grow(1).MinWidth(0).Children(func() {
				ui.Row(c).Gap(px(t, sp2)).AlignItems(ui.Start).MinHeight(px(t, 22)).Children(func() {
					ui.Row(c).Height(px(t, 22)).AlignItems(ui.Center).Shrink(0).Children(func() { statusDot(c, remoteDotColor(c, state.Status)) })
					ui.Text(c, state.Name).FontWeight(600).Grow(1).MinWidth(0).MaxLines(2).Ellipsis("…").Margin(px(t, 2), 0, 0, 0)
				})
				meta := state.Model
				if state.Used != "" {
					meta = i18n.T("%s. %s", meta, state.Used)
				}
				caption(c, meta).MinWidth(0)
				if state.Configured {
					keyRow()
				}
				remoteStreamingRow(c, state, actions)
				ui.Row(c.Key("tags")).Gap(px(t, 6)).AlignItems(ui.Center).Wrap().Children(func() {
					if state.Where != "" {
						tagChip(c, state.Where)
					}
					if state.Realtime {
						tagChip(c, i18n.T("Realtime"))
					}
				})
			})
			return
		}
		ui.Column(c).Gap(px(t, 6)).Grow(1).MinWidth(0).Children(func() {
			ui.Row(c).Gap(px(t, sp2)).AlignItems(ui.Start).MinHeight(px(t, 22)).Children(func() {
				ui.Row(c).Height(px(t, 22)).AlignItems(ui.Center).Shrink(0).Children(func() { statusDot(c, remoteDotColor(c, state.Status)) })
				ui.Text(c, state.Name).FontWeight(600).Grow(1).MinWidth(0).MaxLines(2).Ellipsis("…").Margin(px(t, 2), 0, 0, 0)
				if state.Where != "" {
					ui.Row(c).Height(px(t, 22)).AlignItems(ui.Center).Shrink(0).Children(func() { tagChip(c, state.Where) })
				}
			})
			truncText(c, state.Model).FontSize(px(t, fsCaption)).TextColor(colors.Text2)
			if !state.Configured {
				return
			}
			if state.Used != "" {
				truncText(c, state.Used).FontSize(px(t, fsCaption)).TextColor(colors.Text2)
			}
			keyRow()
		})
	})
	if button.Clicked() {
		actions.openRemoteProvider(state.Kind, state.ID)
	}
}

// remoteStreamingRow is the shared dictation/meeting streaming choice. A
// stream-only service shows the same control disabled, with its limitation.
func remoteStreamingRow(c *ui.Context, state remoteProviderCardState, actions remoteCardsActions) {
	if state.Streaming == nil {
		return
	}
	t := c.Theme()
	on := state.Streaming.On
	ui.Row(c.Key("remote-streaming-row")).Gap(px(t, sp2)).AlignItems(ui.Center).Children(func() {
		ui.Text(c, i18n.T("Streaming")).FontSize(px(t, fsCaption)).TextColor(tok(t).Text2).Grow(1)
		if !state.Streaming.CanChange {
			ui.Text(c, i18n.T("Only streaming")).FontSize(px(t, fsCaption)).TextColor(tok(t).Text3)
		}
		if toggle(c.Key("remote-streaming-"+state.Account), &on).Label(i18n.T("Streaming for %s", state.Name)).
			Disabled(!state.Streaming.CanChange).Changed() {
			actions.setRemoteSpeechStreaming(state.ID, on)
		}
	})
}

// remoteTestStatus renders a predetermined connection-test state and its
// redacted detail. The view chooses the dialog's long or the card's short form.
func remoteTestStatus(c *ui.Context, state remoteTestViewState, long bool) {
	t := c.Theme()
	colors := tok(t)
	text, tooltip := state.Text, state.Tooltip
	if long {
		text, tooltip = state.LongText, state.LongTooltip
	}
	switch state.State {
	case "running":
		ui.Spinner(c).Size(px(t, 14), px(t, 14)).Shrink(0)
		if long {
			caption(c, text).SingleLine().Ellipsis("…").MinWidth(0)
		}
	case "success":
		statusMark(c, icons.CheckCircle, colors.Success, text).Shrink(1).Tooltip(tooltip)
	case "failure":
		if !long {
			statusMark(c, icons.CloseCircle, colors.Danger, text).Shrink(0).Tooltip(tooltip)
			return
		}
		statusMark(c, icons.CloseCircle, colors.Danger, text).Shrink(1).Tooltip(tooltip)
		infoTip(c, tooltip).Shrink(0)
	}
}

// orderArrow is an up or down button of the order list, or an empty box
// of its size at the end where the model cannot move that way.
func orderArrow(c *ui.Context, on bool, key string, ic icons.Icon, tip string, move func()) {
	t := c.Theme()
	if !on {
		ui.Box(c).Size(px(t, 24), px(t, 24)).Shrink(0)
	} else if iconButtonSized(c.Key(key), ic, tip, 24, 14).Shrink(0).Clicked() {
		move()
	}
}

// llmOrderList is If one fails: the services asked, first to last, each
// with arrows and × (dragging works too), and the others under Add.
func llmOrderList(c *ui.Context, state fallbackViewState, actions fallbackActions, list *ui.ListState) {
	rows := state.Order
	t := c.Theme()
	list.Label = func(i int) string { return rows[i].Name }
	// A dragged row goes before row to (len(rows): the end), so from i it lands at to, or to-1 below it.
	list.Reorder = func(dragged []int, to int) {
		if len(dragged) == 1 {
			i := dragged[0]
			actions.moveLLM(rows[i].ID, to-i-min(1, max(0, to-i)))
		}
	}
	k := tok(t)
	rowH := px(t, 44)
	// A hairline card; rows split by hairlines; the arrows keep their column when one is missing.
	ui.Column(c.Key("llm-order-card")).Radius(px(t, radiusCard)).Border(hairline, k.PopLine).Clip().Children(func() {
		ui.List(c.Key("llm-order"), list, len(rows)).Height(rowH * float32(len(rows))).
			ItemKey(func(i int) any { return rows[i].ID }).Rows(func(r ui.ListRow) {
			i, row := r.Index, rows[r.Index]
			ui.Column(c.Key("llm-order-" + row.ID)).Height(rowH).Children(func() {
				if i > 0 {
					ui.Box(c).Height(1).BorderWidth(hairline, 0, 0, 0).BorderColor(k.Line).Shrink(0)
				}
				ui.Row(c).Grow(1).Padding(0, px(t, sp2), 0, px(t, sp3)).Gap(px(t, sp2)).AlignItems(ui.Center).Children(func() {
					ui.Icon(c, icons.SortVertical.Linear).Size(px(t, 14), px(t, 14)).TextColor(k.Text3).Shrink(0)
					ui.Text(c, strconv.Itoa(i+1)).FontSize(px(t, fsCaption)).TextColor(k.Text3).Width(px(t, 14)).Shrink(0)
					ui.Column(c).Grow(1).MinWidth(0).Children(func() {
						ui.Text(c, row.Name).SingleLine().Ellipsis("…").MinWidth(0).Tooltip(row.Name)
					})
					orderArrow(c, row.Up, "llm-order-up-"+row.ID, icons.AltArrowUp, i18n.T("Move %s up", row.Name), func() { actions.moveLLM(row.ID, -1) })
					orderArrow(c, row.Down, "llm-order-down-"+row.ID, icons.AltArrowDown, i18n.T("Move %s down", row.Name), func() { actions.moveLLM(row.ID, 1) })
					orderArrow(c, len(rows) > 1, "llm-order-remove-"+row.ID, icons.Close, i18n.T("Never switch to %s", row.Name), func() { actions.setLLMAsked(row.ID, false) })
				})
			})
		})
	})
	if len(state.Rest) > 0 {
		dropButton(c.Key("llm-order-add"), icons.Add, i18n.T("Add…")).AlignSelf(ui.Start).Menu(func(m *ui.Menu) {
			for _, service := range state.Rest {
				if m.Item(service.Label).Chosen() {
					actions.setLLMAsked(service.Code, true)
				}
			}
		})
	}
}
