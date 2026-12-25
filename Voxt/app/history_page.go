package main

// The History page (/history): a searchable list and an optional detail panel.

import (
	"cmp"
	"strings"
	"time"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/icons"
)

const (
	historyListMinW = 280
	historyGap      = 14 // between the list and the details
	historyRowH     = 52
)

type historyLocalUI struct {
	tab    int
	query  string
	find   finder
	sel    string
	listUI ui.ListState
	// panelWidth is the detail width in DIPs at 100 %, 0 before the first
	// frame reads the saved one; panelResizing is set while a drag lasts.
	panelWidth    float32
	panelResizing bool
	// beside: the last frame had room for the details beside the list.
	beside bool
	// The page's filter.
	hideFailed, onlyRecordings bool
	facts                      bool // the details show their times and settings
	exporting                  bool // the Export… dialog
	export                     historyExportLocalUI
	delAsk                     bool
	delID                      string
}

func historyPage(c *ui.Context, state *historyViewState, actions historyActions, local *historyLocalUI, pageWidth float32) {
	t := c.Theme()
	query := strings.TrimSpace(local.query)
	hits := findHits(query, len(state.Rows), func(index int) []string {
		return []string{state.Rows[index].Title}
	})
	if local.find.advance(hits[len(state.Rows)]) {
		row, _ := rowOf(hits, local.find.cur)
		local.listUI.ScrollIntoView(row)
	}
	current, currentAt := rowOf(hits, local.find.cur)
	topBar(c, i18n.T("History"), i18n.T("Everything Voxt typed for you. Copy it again, or fix what went wrong"), func() {
		if state.blank() {
			return
		}
		if hits[len(state.Rows)] > 0 {
			local.find.count(c, query, hits[len(state.Rows)])
		}
		if local.find.field(c, "hist-search", &local.query, i18n.T("Search history"), px(t, 190)).Changed() {
			actions.searchHistory(local.query)
		}
		moreMenu(c.Key("hist-more"), "", func(menu *ui.Menu) {
			if menu.Item(i18n.T("Show failed")).Checked(!state.HideFailed).Chosen() {
				actions.setHistoryFilter(!state.HideFailed, state.OnlyRecordings)
			}
			if menu.Item(i18n.T("Only with recordings")).Checked(state.OnlyRecordings).Chosen() {
				actions.setHistoryFilter(state.HideFailed, !state.OnlyRecordings)
			}
			menu.Separator()
			if menu.Item(i18n.T("Export…")).Disabled(len(state.Rows) == 0).Chosen() {
				local.exporting = true
			}
			if state.SettingsAvailable && menu.Item(i18n.T("History settings…")).Chosen() {
				actions.openHistorySettingsDialog()
			}
		}).Shrink(0)
	})
	historyExportDialog(c, actions, local)
	pageBody(c).Padding(px(t, 22), px(t, pagePadX), px(t, sp6)).Gap(px(t, 14)).Children(func() {
		if state.FolderNotice != "" {
			notice(c, "hist-missing", noticeWarn, state.FolderNotice, "", func() {
				if ghostButton(c.Key("hist-missing-open"), i18n.T("History settings")).Clicked() {
					actions.openHistorySettingsDialog()
				}
			}, nil)
		}
		if !state.KeepHistory {
			notice(c, "hist-off", noticeInfo, i18n.T("History is off, so new results are not kept."), "", func() {
				if ghostButton(c.Key("hist-privacy"), i18n.T("Open settings")).Clicked() {
					actions.openHistoryPrivacy()
				}
			}, nil)
		}
		if state.Error != "" {
			notice(c, "hist-err", noticeError, i18n.T("Could not read the history."), state.Error, func() {
				if ghostButton(c.Key("hist-retry"), i18n.T("Try again")).Clicked() {
					actions.loadHistory()
				}
			}, nil)
		}
		if local.panelWidth == 0 {
			local.panelWidth = float32(state.DetailWidth)
			if local.panelWidth == 0 {
				local.panelWidth = historyDetailW
			}
		}
		room := min(pageWidth, px(t, widePageMaxW)) - 2*px(t, pagePadX) - px(t, historyGap)
		lo := px(t, historyPanelW)
		hi := max(lo, min(px(t, historyPanelMaxW), room-px(t, historyListMinW)))
		width := min(max(px(t, local.panelWidth), lo), hi)
		local.beside = room-lo >= px(t, historyListMinW)
		views := func() {
			ui.Row(c).AlignItems(ui.Center).Shrink(0).Children(func() {
				if tabs(c, "hist-tab", i18n.T("Feature"), &local.tab, state.Tabs...) {
					actions.showHistoryTab(local.tab)
				}
			})
		}
		if state.Empty != nil && state.Read {
			if !state.blank() {
				views()
			}
			historyEmpty(c, state.Empty, actions)
			return
		}
		ui.Row(c).Grow(1).MinHeight(0).AlignItems(ui.Stretch).Children(func() {
			ui.Column(c).Grow(1).MinWidth(0).MinHeight(0).Gap(px(t, sp2)).Children(func() {
				views()
				if !state.Read {
					return
				}
				c.After(time.Minute)
				inset := px(t, sp1)
				groupCard(c).Shrink(1).MinHeight(0).Children(func() {
					ui.List(c.Key("hist-list"), &local.listUI, len(state.Rows)).Height(float32(len(state.Rows))*px(t, historyRowH) + 2*inset).
						Shrink(1).MinHeight(0).Padding(inset).
						ItemKey(func(index int) any { return state.Rows[index].ID }).Rows(func(row ui.ListRow) {
						at := -1
						if row.Index == current {
							at = currentAt
						}
						historyRow(c, &state.Rows[row.Index], query, at, actions, local)
					})
				})
			})
			if state.Detail == nil {
				return
			}
			if !local.beside {
				sidePanel(c, "hist-detail", lo, false, i18n.T("Entry details"), func() {
					if !local.delAsk {
						actions.closeHistoryDetail()
					}
				}, func() { historyDetail(c, state.Detail, actions, local) })
				return
			}
			width = historyDetailDivider(c, actions, local, width, hi)
			ui.Column(c).Width(width).Shrink(0).MinHeight(0).Children(func() {
				groupCard(c).Shrink(1).MinHeight(0).Children(func() {
					ui.Scroll(c.Key("hist-detail")).Shrink(1).MinHeight(0).Label(i18n.T("Entry details")).Children(func() {
						historyDetail(c, state.Detail, actions, local)
					})
				})
			})
		})
	})
}

// blank reports whether there is no history at all, rather than none on a tab or for a search.
func (state *historyViewState) blank() bool {
	return state.Empty != nil && !state.Empty.Filter && !state.Empty.Search && state.Empty.Kind == ""
}

func historyEmpty(c *ui.Context, state *historyEmptyViewState, actions historyActions) {
	if state.Filter {
		emptyState(c, icons.LineFilter, state.Title, "", func() {
			if ghostButton(c.Key("hist-clear-filter"), state.ActionLabel).Clicked() {
				actions.setHistoryFilter(false, false)
			}
		})
		return
	}
	if state.Search {
		emptyState(c, icons.LineSearch, state.Title, "", func() {
			if ghostButton(c.Key("hist-clear-search"), state.ActionLabel).Clicked() {
				actions.searchHistory("")
			}
		})
		return
	}
	icon := icons.LineHistory
	key := "hist-go-transcribe"
	switch state.Kind {
	case "translate":
		icon = translateIcon
		key = "hist-go-translate"
	case "rewrite":
		icon = rewriteIcon
		key = "hist-go-rewrite"
	}
	var action func()
	if state.ActionLabel != "" {
		action = func() {
			if primaryButton(c.Key(key), state.ActionLabel).Clicked() {
				actions.openHistoryFeature(cmp.Or(state.Kind, "transcribe"))
			}
		}
	}
	emptyState(c, icon, state.Title, state.Body, action)
}

func historyRow(c *ui.Context, state *historyRowViewState, query string, at int, actions historyActions, local *historyLocalUI) {
	t := c.Theme()
	colors := tok(t)
	row := ui.ButtonBase(c.Key("hist-row-"+state.ID)).Height(px(t, historyRowH)).Padding(0, px(t, sp3)).Radius(px(t, 7)).
		Label(state.Title).Gap(px(t, 10)).AlignItems(ui.Center).Role(ui.RoleGroup)
	switch {
	case state.Selected:
		row.Background(colors.AccentSoft)
	case row.Hovered():
		row.Background(colors.RowHover)
	}
	if row.Clicked() {
		if state.Selected && !local.beside {
			actions.closeHistoryDetail()
		} else {
			actions.openHistoryDetail(state.ID)
		}
	}
	entryMenu(c, row, state, actions, local, true, func() { actions.openHistoryDetail(state.ID) })
	row.Children(func() {
		ui.Column(c).Grow(1).MinWidth(0).LineHeight(textLine).Children(func() {
			markedText(c, state.Title, query, at).SingleLine().Ellipsis("…").MinWidth(0)
			ui.Text(c, state.Meta).FontSize(px(t, 12)).TextColor(colors.Ink(.5)).SingleLine().Ellipsis("…").MinWidth(0)
		})
		if state.Retry.Active {
			ui.Spinner(c.Key("hist-retrying")).Size(px(t, 12), px(t, 12)).Shrink(0)
			return
		}
		if !row.Hovered() {
			return
		}
		if state.Retry.Available && state.Retry.Wanted {
			if rowButton(c.Key("retry"), i18n.T("Retry")).Label(i18n.T("Retry “%s”", state.Title)).Disabled(state.Retry.Disabled).Clicked() {
				actions.retryHistoryEntry(state.ID)
			}
		} else if state.CopyText != "" {
			copyWordButton(c, rowButton(c.Key("copy"), "").Label(i18n.T("Copy “%s”", state.Title)), func() { actions.copyHistoryText(state.CopyText) })
		}
	})
}

func rowButton(c *ui.Context, label string) ui.Element {
	t := c.Theme()
	return ui.Button(c, label).Height(px(t, 22)).FontSize(px(t, 12)).Shrink(0)
}
