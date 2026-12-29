package main

import (
	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
)

type probeActions interface {
	testKeys(string)
	keysShown()
	stopKeys()
	advanceProbe()
	retryProbe()
	troubleshootShortcut()
}

// Keep the test modal open until the user closes it, even after success.
func shortcutTestDialog(c *ui.Context, v shortcutProbeView, actions probeActions) {
	t := c.Theme()
	k := tok(t)
	open := true
	actions.keysShown()
	dialogFrame(c, "test-shortcut", &open, v.Title, v.Progress, px(t, 452), func() {
		if v.Finished {
			for _, r := range v.Results {
				ui.Row(c).AlignItems(ui.Center).Gap(px(t, sp2)).Padding(px(t, 4), 0).Children(func() {
					ui.Text(c, r.Title).Grow(1).MinWidth(0).SingleLine().Ellipsis("…")
					keycap(c, r.Keys)
					if r.Passed {
						tintChip(c, i18n.T("Matched"), k.Success)
					} else if r.Unmatched {
						tintChip(c, i18n.T("Not matched"), k.Warning)
					} else {
						tagChip(c, i18n.T("Skipped"))
					}
				})
			}
			return
		}
		if v.All {
			ui.Row(c).Gap(px(t, 4)).Children(func() {
				for i := range v.Count {
					color := k.Fill
					if i <= v.Index {
						color = k.Accent
					}
					ui.Box(c).Grow(1).Basis(0).Height(px(t, 3)).Radius(px(t, 2)).Background(color)
				}
			})
		}
		ui.Column(c).Padding(px(t, sp4), 0).Gap(px(t, sp3)).AlignItems(ui.Center).Children(func() {
			ui.Text(c, v.Feature+" · "+v.Instruction).FontWeight(500).TextColor(k.Text2)
			face, line := k.Raised, k.Ink(.16)
			if v.Passed {
				face, line = k.AccentSoft, k.Accent
			}
			ui.Box(c).Height(px(t, 62)).MinWidth(px(t, 106)).Padding(0, px(t, 22)).Radius(px(t, 12)).Border(1, line).Background(face).Center().Children(func() {
				ui.Text(c, v.Keys).FontWeight(600).FontSize(px(t, 23)).TextColor(k.Text).SingleLine().Ellipsis("…").MaxWidth(px(t, 320)).Tooltip(v.Keys)
			})
		})
		ui.Row(c).AlignItems(ui.Center).MinHeight(px(t, 48)).Padding(px(t, sp3)).Radius(px(t, 9)).Background(k.Fill).Gap(px(t, sp2)).Children(func() {
			color := k.Text2
			if v.Passed || v.Down {
				color = k.AccentInk
			} else if v.Observed != "" {
				color = k.Warning
			}
			statusDot(c, color)
			ui.Text(c, v.Status).TextColor(color).FontWeight(500).Grow(1).MinWidth(0)
			if v.Observed != "" {
				keycap(c, v.Observed).MaxWidth(px(t, 215)).Ellipsis("…").Tooltip(v.Observed)
			}
		})
		if v.CheckTitle != "" {
			ui.Column(c.Key("diagnosis")).Gap(px(t, sp1)).Padding(px(t, sp3)).Radius(px(t, 9)).Background(k.Warning.Alpha(.08)).Children(func() {
				ui.Text(c, v.CheckTitle).FontWeight(600).TextColor(k.Warning)
				if v.Advice != "" {
					caption(c, v.Advice).TextColor(k.Text)
				}
			})
		}
		if v.Hint != "" {
			caption(c, v.Hint).TextColor(k.Text2)
		}
		caption(c, i18n.T("Testing won’t record audio or run Voxt actions.")).TextColor(k.Text3)
	}, func() {
		check := func() {
			if v.Passed || v.Finished {
				return
			}
			if v.CheckTitle != "" {
				if ghostButton(c.Key("retry-step"), i18n.T("Retry this step")).Clicked() {
					actions.retryProbe()
				}
			} else if ghostButton(c.Key("diagnose"), i18n.T("Troubleshoot")).Clicked() {
				actions.troubleshootShortcut()
			}
		}
		if v.All && !v.Finished {
			if ghostButton(c.Key("exit"), i18n.T("End test")).Clicked() {
				open = false
			}
			ui.Spacer(c)
			check()
			if ui.Button(c.Key("skip"), i18n.T("Skip this shortcut")).Disabled(v.Passed).Clicked() {
				actions.advanceProbe()
			}
		} else {
			check()
			if (v.Finished || v.Passed) && ghostButton(c.Key("restart"), i18n.T("Start over")).Clicked() {
				actions.retryProbe()
			}
			ui.Spacer(c)
			if v.Finished && v.Pending > 0 && ghostButton(c.Key("repeat-pending"), i18n.T("Retest pending (%d)", v.Pending)).Clicked() {
				actions.testKeys(retestID)
			}
			if primaryButton(c.Key("finish"), i18n.T("Done")).Clicked() {
				open = false
			}
		}
	})
	if !open {
		actions.stopKeys()
	}
}
