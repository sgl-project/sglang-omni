package main

// Settings → Experimental's tuning rows (settings_tuning_state.go).

import (
	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
)

type tuningActions interface {
	setTuning(key string, value float64, on bool, choice string)
	resetTuning()
}

func tuningSettings(c *ui.Context, groups []tuningGroupViewState, actions tuningActions) {
	t := c.Theme()
	changed := false
	for _, g := range groups {
		for _, row := range g.Rows {
			changed = changed || row.Changed
		}
	}
	for gi, g := range groups {
		ui.Row(c).Gap(px(t, sp2)).AlignItems(ui.Center).Children(func() {
			ui.Column(c).Grow(1).MinWidth(0).Children(func() { sectionTitleTip(c, g.Title, g.Note) })
			if gi == 0 && changed && ghostButton(c.Key("tuning-reset"), i18n.T("Restore defaults")).Clicked() {
				actions.resetTuning()
			}
		})
		tuningPictureView(c, "tuning-picture-"+string(rune('a'+gi)), g.Picture) // settings_tuning_picture_view.go
		for _, row := range g.Rows {
			settingRowNoteTip(c, "tuning-"+row.Key, row.Title, row.Help, row.Default, func() {
				switch row.Kind {
				case "number":
					v := row.Value
					if numberInput(c.Key("tuning-"+row.Key+"-n"), &v, row.Lo, row.Hi, row.Step, numOpts{Label: row.Title}) {
						actions.setTuning(row.Key, v, false, "")
					}
					if row.Unit != "" {
						caption(c, row.Unit)
					}
				case "switch":
					on := row.On
					if ui.Switch(c.Key("tuning-"+row.Key+"-s"), &on).Label(row.Title).Changed() {
						actions.setTuning(row.Key, 0, on, "")
					}
				default:
					choice := row.Choice
					if ui.Select(c.Key("tuning-"+row.Key+"-c"), &choice, row.Options).Label(row.Title).Width(px(t, 160)).Changed() {
						actions.setTuning(row.Key, 0, false, choice)
					}
				}
			})
			if settingsSearchShows(row.Title, row.Help, row.Default) {
				tuningEffects(c, row)
			}
		}
	}
}

// tuningEffects shows under a row what raising and lowering it do (a
// switch: on and off).
func tuningEffects(c *ui.Context, row tuningRowViewState) {
	t := c.Theme()
	ui.Column(c.Key("tuning-" + row.Key + "-effects")).Gap(px(t, 2)).Children(func() {
		if row.Stage != "" {
			caption(c, row.Stage)
		}
		for _, e := range row.Effects {
			ui.Row(c).Gap(px(t, 6)).AlignItems(ui.Start).Children(func() {
				caption(c, e.Label).Shrink(0).Width(px(t, 64))
				caption(c, e.Text).Grow(1).MinWidth(0)
			})
		}
	})
}
