package main

// Settings → Experimental's tuning rows (settings_tuning_state.go).

import (
	"strings"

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
	var units []string
	for _, g := range groups {
		for _, row := range g.Rows {
			changed = changed || row.Changed
			units = append(units, row.Unit)
		}
	}
	unitWidth := widestText(c, px(t, fsCaption), units...)
	for gi, g := range groups {
		ui.Row(c).Gap(px(t, sp2)).AlignItems(ui.Center).Children(func() {
			ui.Column(c).Grow(1).MinWidth(0).Children(func() { sectionTitleTip(c, g.Title, g.Note) })
			if gi == 0 && changed && ghostButton(c.Key("tuning-reset"), i18n.T("Restore defaults")).Clicked() {
				actions.resetTuning()
			}
		})
		tuningPictureView(c, "tuning-picture-"+string(rune('a'+gi)), g.Picture) // settings_tuning_picture_view.go
		for _, row := range g.Rows {
			settingRowNoteTip(c, "tuning-"+row.Key, row.Title, tuningTip(row), row.Default, func() {
				switch row.Kind {
				case "number":
					v := row.Value
					if numberInput(c.Key("tuning-"+row.Key+"-n"), &v, row.Lo, row.Hi, row.Step, numOpts{Label: row.Title}) {
						actions.setTuning(row.Key, v, false, "")
					}
					unitCaption(c, row.Unit, unitWidth)
				case "switch":
					on := row.On
					if ui.Switch(c.Key("tuning-"+row.Key+"-s"), &on).Label(row.Title).Changed() {
						actions.setTuning(row.Key, 0, on, "")
					}
				default:
					choice := row.Choice
					if ui.Select(c.Key("tuning-"+row.Key+"-c"), &choice, row.Options).Label(row.Title).Width(px(t, numberInputWidth+sp2) + unitWidth).Changed() {
						actions.setTuning(row.Key, 0, false, choice)
					}
				}
			})
		}
	}
}

// tuningTip is a row's ⓘ: what it is, what raising and lowering it do
// (a switch: on and off), and the model work it changes, so the page
// itself shows only the rows and the pictures.
func tuningTip(row tuningRowViewState) string {
	lines := []string{row.Help, ""}
	for _, e := range row.Effects {
		lines = append(lines, i18n.T("%s: %s", e.Label, e.Text))
	}
	if row.Stage != "" {
		lines = append(lines, "", row.Stage)
	}
	return strings.Join(lines, "\n")
}
