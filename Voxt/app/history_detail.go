package main

// A history entry's details and the shared delete confirmation.

import (
	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/icons"
)

func historyDetail(c *ui.Context, state *historyDetailViewState, actions historyActions, local *historyLocalUI) {
	t := c.Theme()
	k := tok(t)
	ui.Column(c.Key("hist-detail-"+state.ID)).Padding(px(t, 14), px(t, 16)).Gap(px(t, 12)).Children(func() {
		ui.Row(c).Gap(px(t, 6)).AlignItems(ui.Center).Children(func() {
			truncText(c, state.Meta).FontSize(px(t, 12)).TextColor(k.Ink(.5)).Grow(1)
			moreMenu(c.Key("hist-more"), i18n.T("More about this entry"), func(menu *ui.Menu) {
				if state.CanReveal && menu.Item(i18n.Platform("Show recording in Finder", "Show recording in File Explorer")).Chosen() {
					actions.showHistoryRecording(state.ID)
				}
				if menu.Item(i18n.T("Add a word to Dictionary…")).Chosen() {
					actions.addWordFromHistory()
				}
				menu.Separator()
				if menu.Item(i18n.T("Delete")).Chosen() {
					local.delAsk, local.delID = true, state.ID
				}
			})
			if !local.beside && iconButton(c.Key("panel-close"), icons.Close, i18n.T("Close")).Clicked() {
				actions.closeHistoryDetail()
			}
		})
		if state.Failed != "" {
			ui.Text(c, state.Failed).FontWeight(600)
			ui.Text(c, state.Reason).TextColor(k.Ink(.7)).LineHeight(1.55).Selectable()
		}
		for _, block := range state.TextBlocks {
			detailBlock(c, block.Key, block.Title, block.CopyLabel, func() { actions.copyHistoryText(block.Text) }, func() {
				if !block.Formatted || !actions.transcriptResult(c, state.ID, block.Text, state.Transcript, block.Streaming) {
					text := readingFont(ui.Text(c, block.Text).Selectable(), state.ReadingFont)
					if block.Title != "" {
						text.TextColor(k.Ink(.7))
					}
				}
			})
		}
		if state.Note != "" {
			ui.Text(c.Key("hist-note"), state.Note).FontSize(px(t, 12)).TextColor(k.Ink(.5)).LineHeight(1.45).Selectable()
		}
		historyButtons(c, state, actions)
		if state.Kept != "" {
			ui.Text(c, state.Kept).FontSize(px(t, 12)).TextColor(k.Ink(.5)).Margin(px(t, -4), 0, 0, 0)
		}
		historyFactList(c, state.Facts, local)
	})
}

// historyButtons are an entry's: Copy and Polish again, or Retry.
func historyButtons(c *ui.Context, state *historyDetailViewState, actions historyActions) {
	t := c.Theme()
	if state.Retry.Active {
		ui.Row(c.Key("hist-detail-retrying")).Gap(px(t, sp2)).AlignItems(ui.Center).Children(func() {
			ui.Spinner(c).Size(px(t, 14), px(t, 14))
			caption(c, state.Retry.StageText)
		})
		return
	}
	if state.CopyText == "" && state.RetryButton == "" {
		return
	}
	ui.Row(c.Key("hist-detail-buttons")).Wrap().Gap(px(t, 6)).AlignItems(ui.Center).Children(func() {
		if state.Failed == "" && state.CopyText != "" && ui.Button(c.Key("copy"), i18n.T("Copy")).Clicked() {
			actions.copyHistoryText(state.CopyText)
		}
		if state.RetryButton == "" {
			return
		}
		build := ui.Button
		if state.Failed != "" {
			build = primaryButton
		}
		if build(c.Key("hist-detail-retry"), state.RetryButton).Disabled(state.Retry.Disabled).Clicked() {
			actions.retryHistoryEntry(state.ID)
		}
	})
}

// historyFactList folds an entry's times and settings under one line.
func historyFactList(c *ui.Context, facts []historyFactViewState, local *historyLocalUI) {
	if len(facts) == 0 {
		return
	}
	t := c.Theme()
	k := tok(t)
	ui.Column(c.Key("hist-facts")).Gap(px(t, sp2)).Children(func() {
		ui.Box(c).Height(1).Shrink(0).BorderWidth(hairline, 0, 0, 0).BorderColor(k.Ink(.08))
		toggle := ghostBase(c.Key("toggle")).Height(px(t, 20)).Padding(0, px(t, 2)).Gap(px(t, 2)).AlignSelf(ui.Start).
			Label(i18n.T("Times and settings")).Expanded(local.facts)
		toggle.Children(func() {
			ui.Text(c, i18n.T("Times and settings")).FontSize(px(t, 12)).TextColor(k.Ink(.55))
			chevron := ui.Icon(c, icons.LineForward.Linear).Size(px(t, 13), px(t, 13)).TextColor(k.Ink(.55))
			if local.facts {
				chevron.Rotate(90)
			}
		})
		if toggle.Clicked() {
			local.facts = !local.facts
		}
		if !local.facts {
			return
		}
		ui.Grid(c.Key("list")).ColumnTracks(ui.Fixed(px(t, 96)), ui.Fr(1)).GapX(px(t, 10)).GapY(px(t, 4)).Children(func() {
			for _, fact := range facts {
				ui.Text(c.Key("label-"+fact.Label), fact.Label).FontSize(px(t, 12)).TextColor(k.Ink(.5))
				ui.Text(c.Key("fact-"+fact.Label), fact.Value).FontSize(px(t, 12)).Selectable().MinWidth(0)
			}
		})
	})
}

// detailBlock is a text of an entry: its name above it, "" for none, what
// body builds, and Copy under the pointer.
func detailBlock(c *ui.Context, key, name, copyLabel string, copyText, body func()) {
	t := c.Theme()
	block := ui.Row(c.Key(key)).Gap(px(t, sp2)).AlignItems(ui.Start)
	block.Children(func() {
		ui.Column(c).Grow(1).MinWidth(0).Gap(px(t, 2)).LineHeight(1.55).Children(func() {
			if name != "" {
				ui.Text(c, name).FontSize(px(t, 12)).FontWeight(600).TextColor(tok(t).Ink(.5))
			}
			body()
		})
		b := iconButtonSized(c.Key("copy"), icons.LineCopy, copyLabel, 22, 13)
		if !block.Hovered() && !b.Focused() {
			b.Opacity(0)
		}
		if b.Clicked() {
			copyText()
		}
	})
}

func historyDeleteDialog(c *ui.Context, local *historyLocalUI, actions historyActions) {
	if !local.delAsk {
		return
	}
	dialogFrame(c, "hist-del", &local.delAsk, i18n.T("Delete this entry?"), "", 420, func() {
		ui.Text(c, i18n.T("Its text and recording will be deleted. This cannot be undone."))
	}, func() {
		ui.Spacer(c)
		if ui.Button(c.Key("hist-del-cancel"), i18n.T("Cancel")).AutoFocus().Clicked() {
			local.delAsk = false
		}
		if recordButton(c.Key("hist-del-ok"), i18n.T("Delete")).Clicked() {
			local.delAsk = false
			actions.deleteHistoryEntry(local.delID)
		}
	})
}
