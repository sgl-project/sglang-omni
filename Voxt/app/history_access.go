package main

// Settings → Privacy's Other programs section.

import (
	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
)

type historyAccessLocalUI struct {
	historyAccess bool
	ask           bool
}

func historyAccessSection(c *ui.Context, state *historyAccessViewState, actions historyAccessActions, local *historyAccessLocalUI) {
	note := i18n.T("For your own scripts")
	if state.LastRead != "" {
		note = i18n.T("Last read: %s", state.LastRead)
	}
	settingRowNoteTip(c, "priv-access", i18n.Platform("Let programs on this Mac read the history", "Let programs on this PC read the history"), i18n.T("When off, Voxt's read command stops working. Programs running under your account can still open Voxt's data files directly."), note, func() {
		if toggle(c.Key("priv-access"), &local.historyAccess).Label(i18n.T("Allow reading")).Changed() {
			if local.historyAccess {
				local.historyAccess = false
				local.ask = true
			} else {
				actions.setHistoryAccess(false)
			}
		}
	})
	historyAccessDialogs(c, state, actions, local)
}

func historyAccessDialogs(c *ui.Context, state *historyAccessViewState, actions historyAccessActions, local *historyAccessLocalUI) {
	t := c.Theme()
	if local.ask {
		modal(c.Key("priv-access-ask"), &local.ask, func() {
			ui.Text(c, i18n.Platform("Let programs on this Mac read the history?", "Let programs on this PC read the history?")).Bold()
			ui.Text(c, i18n.T("Any program you run can then read the text Voxt transcribed, translated and rewrote and the app names, but not the recordings or web addresses. Voxt cannot see where a program sends it.")).Width(px(t, 380))
			ui.Row(c).Gap(px(t, sp2)).Justify(ui.End).Children(func() {
				if ui.Button(c.Key("priv-access-cancel"), i18n.T("Cancel")).AutoFocus().Clicked() {
					local.ask = false
				}
				if primaryButton(c.Key("priv-access-ok"), i18n.T("Turn on")).Clicked() {
					local.ask = false
					actions.setHistoryAccess(true)
				}
			})
		})
	}
}
