package main

// The App enhancement page (/app-enhancement): the switch, groups, the
// selected group's editor, and dialogs. Controllers own every
// rule, setting, helper, and store change; this file only renders view state.

import (
	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
)

type appEnhancementLocalUI struct {
	sel     string
	editing bool // the sheet with a rule's settings is open
	sheet   sheetMotion
	// instruction is the text sheet over it.
	instruction labSheetUI
	// The fields of the group editFor, as typed.
	editFor string
	name    string
	// The website rule being added, and why it is not valid.
	urlIn  string
	urlErr string
	// The key after inserting: the select's label, the typed keys.
	keySel    string
	keyCustom bool
	keyText   string
	keyErr    string
	// The Add apps dialog's local controls.
	appsOpen  bool
	appsQuery string
	bundleIn  string
	// The Browsers dialog's local controls.
	browsersOpen bool
	brID, brName string
	// The Delete dialog.
	delAsk bool
}

// aeDetailW is the width of the chosen rule beside the list.
const aeDetailW = 380

func appEnhancementPage(c *ui.Context, state *appEnhancementViewState, actions appEnhancementActions, local *appEnhancementLocalUI, pageWidth float32, iconSource appEnhancementIconSource) {
	t := c.Theme()
	topBar(c, i18n.T("App rules"), i18n.T("Write differently in the apps you choose"), func() {
		if state.Detail == nil {
			return // the empty page has it
		}
		if primaryButton(c.Key("ae-new"), i18n.T("New rule…")).Clicked() {
			actions.addAppEnhancementGroup()
		}
	})
	pageScroll(c, "ae-main").Grow(1).MinHeight(0).Children(func() {
		ui.Column(c).FillWidth().MaxWidth(px(t, 900+2*pagePadX)).AlignSelf(ui.Center).Padding(px(t, 22), px(t, pagePadX), px(t, 40)).Gap(px(t, groupGap)).Children(func() {
			if !state.Enabled {
				pageNotice(c, "ae-off", noticeInfo, i18n.T("App rules are off"), i18n.T("Every app uses the features’ own instructions. Put them back in Lab, How it works"), nil)
			}
			if state.Error != "" {
				pageNotice(c, "ae-err", noticeError, i18n.T("Voxt can’t read your app rules"), state.Error, nil)
			}
			if state.Detail == nil {
				appEnhancementEmpty(c, actions, local)
			} else {
				split := ui.Row(c).Gap(px(t, sp3)).AlignItems(ui.Start).Shrink(0)
				if pageWidth < px(t, 640) {
					split.Column().AlignItems(ui.Stretch)
				}
				split.Children(func() {
					list := groupCard(c.Key("ae-groups")).Padding(px(t, sp1)).Label(i18n.T("Rules"))
					if pageWidth >= px(t, 640) {
						list.Grow(1).Basis(0).MinWidth(0)
					}
					list.Children(func() { appEnhancementGroupList(c, state, local) })
					detail := groupCard(c.Key("ae-detail")).Padding(px(t, 14), px(t, sp4)).Gap(px(t, sp3)).Shrink(0)
					if pageWidth >= px(t, 640) {
						detail.Width(min(px(t, aeDetailW), pageWidth*0.46))
					}
					detail.Children(func() { appEnhancementSummary(c, state.Detail, actions, local) })
				})
			}
			settingGroup(c, "", func() {
				settingRowNote(c, "ae-browsers-row", i18n.T("Browsers for website rules"), i18n.T("Safari, Chrome, Arc, Edge and yours"), func() {
					if ui.Button(c.Key("ae-browsers"), i18n.T("Edit…")).Label(i18n.T("Browsers")).Clicked() {
						actions.openAppEnhancementBrowsers()
					}
				})
			})
		})
	})
	appEnhancementEditor(c, state.Editor, actions, local)
	appEnhancementAppsDialogView(c, state.Apps, state.Editor, actions, local, iconSource)
	appEnhancementBrowsersDialogView(c, state.Browsers, actions, local, iconSource)
	appEnhancementDeleteDialogView(c, state.Delete, actions, local)
}

func appEnhancementEmpty(c *ui.Context, actions appEnhancementActions, local *appEnhancementLocalUI) {
	emptyState(c, appEnhancementIcon, i18n.T("No app rules yet"),
		i18n.T("A rule changes how Voxt writes in the apps you choose, like code in Terminal or a polite tone in Mail"), func() {
			if primaryButton(c.Key("ae-empty-new"), i18n.T("New rule…")).Clicked() {
				actions.addAppEnhancementGroup()
			}
		})
}

func appEnhancementGroupList(c *ui.Context, state *appEnhancementViewState, local *appEnhancementLocalUI) {
	t := c.Theme()
	k := tok(t)
	for _, group := range state.Groups {
		listRow(c, "ae-group-"+group.ID, group.Selected, func() { local.sel = group.ID }, func() {
			rowText(c).Grow(1).Children(func() {
				name := ui.Text(c, group.Name).FontWeight(500).SingleLine().Ellipsis("…").MinWidth(0)
				if !group.Enabled {
					name.TextColor(k.Text2)
				}
				ui.Text(c, group.Summary).FontSize(px(t, fsCaption)).TextColor(k.Text2).SingleLine().Ellipsis("…").MinWidth(0)
			})
			if group.Matches {
				tintChip(c, i18n.T("In front now"), labColor(t))
			}
			if !group.Enabled {
				tagChip(c, i18n.T("Off"))
			}
		}, nil)
	}
}

// appEnhancementSummary is the chosen rule, read only; Edit… opens its editor.
func appEnhancementSummary(c *ui.Context, state *appEnhancementGroupDetail, actions appEnhancementActions, local *appEnhancementLocalUI) {
	t := c.Theme()
	k := tok(t)
	ui.Row(c).Gap(px(t, sp2)).AlignItems(ui.Start).Children(func() {
		ui.Column(c).Grow(1).MinWidth(0).Gap(px(t, 2)).Children(func() {
			ui.Text(c, state.Title).FontSize(px(t, 14)).FontWeight(600).SingleLine().Ellipsis("…").MinWidth(0)
			caption(c, state.Where)
		})
		moreMenu(c.Key("ae-more"), "", func(menu *ui.Menu) {
			if menu.Item(i18n.T("Duplicate")).Chosen() {
				actions.duplicateAppEnhancementGroup(state.ID)
			}
			if menu.Item(i18n.T("Delete rule…")).Chosen() {
				local.delAsk = true
			}
		})
	})
	for _, fact := range state.Facts {
		ui.Row(c.Key(fact.Name)).Gap(px(t, sp3)).AlignItems(ui.Start).LineHeight(1.5).Children(func() {
			ui.Text(c, fact.Name).FontSize(px(t, 12)).FontWeight(600).TextColor(k.Text2).Width(px(t, 90)).Shrink(0)
			ui.Text(c, fact.Text).Grow(1).MinWidth(0).MaxLines(8).Ellipsis("…").Selectable()
		})
	}
	if primaryButton(c.Key("ae-edit"), i18n.T("Edit…")).AlignSelf(ui.Start).Clicked() {
		local.editing = true
	}
}
