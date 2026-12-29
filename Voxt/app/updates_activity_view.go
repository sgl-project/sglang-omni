package main

import (
	"strconv"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
)

// All addresses are rebuilt from constant origins and validated tags or
// commit IDs. GitHub subjects are plain UI text, never formatted Markdown.
func projectActivitySection(c *ui.Context, state *projectActivityViewState, bundled string, actions updatesActions) {
	settingGroup(c, i18n.T("Development activity"), func() {
		if bundled != "" {
			settingRowNote(c, "activity-bundled", i18n.T("MLX in this installation"), bundled, func() {})
		}
		settingRowNote(c, "activity-watch", i18n.T("Follow Mac, Windows and MLX"), i18n.T("While open, checks GitHub every five minutes and upstream MLX every ten. Includes betas. No code is installed."), func() {
			if state == nil {
				if ui.Button(c.Key("activity-show"), i18n.T("Show changes")).Clicked() {
					actions.showProjectActivity(true)
				}
			} else if ui.Button(c.Key("activity-hide"), i18n.T("Stop following")).Clicked() {
				actions.showProjectActivity(false)
			}
		})
		if state == nil {
			return
		}
		settingRowNote(c, "activity-status", i18n.T("GitHub activity"), state.Note, func() {
			if !state.Busy && !state.Limited && ui.Button(c.Key("activity-refresh"), i18n.T("Refresh now")).Clicked() {
				actions.refreshProjectActivity()
			}
		})
		for i, item := range state.Rows {
			key := "project-change-" + strconv.Itoa(i)
			settingRowNote(c, key, item.Title, item.Detail, func() {
				if item.Address != "" {
					ui.Link(c.Key(key+"-link"), i18n.T("View on GitHub"), item.Address).FontSize(px(c.Theme(), fsCaption))
				}
			})
		}
	})
}
