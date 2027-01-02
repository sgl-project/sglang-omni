package main

// The rows and titles every settings section and settings-like page builds
// from (shell_settings.go): a setting's row with its ⓘ, a row with a note
// under it, and section titles (with a tip, with an add button).

import (
	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/icons"
)

// settingText is a setting's name, a ⓘ beside it (tip, "" for none) and a line under it (note, "" for none).
func settingText(c *ui.Context, title, tip, note string) ui.Element {
	t := c.Theme()
	return rowText(c).Gap(px(t, 2)).Children(func() {
		ui.Row(c).Gap(px(t, 6)).AlignItems(ui.Center).Children(func() {
			settingsName(c, title).MinWidth(0)
			if tip != "" {
				infoTip(c, tip)
			}
		})
		if note != "" {
			settingsCaption(c, note).Selectable()
		}
	})
}

// settingRow is a setting: its name over what it does (desc, "" for none)
// and its control on the right (formRow in ui_layout.go).
func settingRow(c *ui.Context, key, title, desc string, control func()) {
	under, _ := splitHelp(desc)
	if !settingsSearchShowsWith([]string{desc}, title, under) {
		return
	}
	formRow(c, key, title, desc, control)
}

// settingRowTip is settingRow with its help always behind the ⓘ.
func settingRowTip(c *ui.Context, key, title, tip string, control func()) {
	settingRowNoteTip(c, key, title, tip, "", control)
}

// settingRowNote is a setting whose description is a state to read at
// once (a path, what is missing, a version): it shows under the name.
func settingRowNote(c *ui.Context, key, title, note string, control func()) {
	settingRowNoteTip(c, key, title, "", note, control)
}

// settingRowNoteTip is settingRowNote with a ⓘ beside the name telling
// what the setting does (tip, "" for none).
func settingRowNoteTip(c *ui.Context, key, title, tip, note string, control func()) {
	settingRowWith(c, key, title, tip, note, nil, control)
}

// settingRowWith is settingRowNoteTip with what under builds below the note.
// underText are texts of it that a search finds.
func settingRowWith(c *ui.Context, key, title, tip, note string, under, control func(), underText ...string) {
	if !settingsSearchShowsWith([]string{tip}, append([]string{title, note}, underText...)...) {
		return
	}
	t := c.Theme()
	inGroup(c, ui.Row(c.Key(key)).Wrap().GapX(px(t, sp3)).GapY(px(t, 6)).AlignItems(ui.Center)).Children(func() {
		ui.Column(c).Grow(1).Basis(px(t, 200)).MinWidth(px(t, 140)).Gap(px(t, 2)).Children(func() {
			settingText(c, title, tip, note)
			if under != nil {
				under()
			}
		})
		ui.Row(c).Wrap().Gap(px(t, sp2)).AlignItems(ui.Center).Shrink(1).MinWidth(0).Children(control)
	})
}

// sectionTitle heads a group of settings.
func sectionTitle(c *ui.Context, title string) {
	if !settingsSearchShows(title) {
		return
	}
	t := c.Theme()
	sectionTitleText(c, title).Margin(px(t, sp2), 0, 0, 0)
}

func sectionTitleText(c *ui.Context, title string) ui.Element {
	t := c.Theme()
	return settingsName(c, title).FontWeight(600).TextColor(tok(t).Text2)
}

// sectionTitleTip is sectionTitle with a ⓘ beside it: the margin goes on
// the row, so the title and the ⓘ share one centre line.
func sectionTitleTip(c *ui.Context, title, tip string) {
	t := c.Theme()
	ui.Row(c).Gap(px(t, 6)).AlignItems(ui.Center).Margin(px(t, sp2), 0, 0, 0).Children(func() {
		sectionTitleText(c, title)
		infoTip(c, tip)
	})
}

// navRow is a row of a group that leads somewhere: value ("" for none) and a chevron at its right.
func navRow(c *ui.Context, key, title, note, value string, open func()) {
	navRowMark(c, key, title, note, value, nil, open)
}

// navRowTip is navRow with an ⓘ after the title that explains it.
func navRowTip(c *ui.Context, key, title, tip, value string, open func()) {
	navRowWith(c, key, title, "", value, func() { infoTip(c.Key(key+"-tip"), tip).Shrink(0) }, open, tip)
}

// navRowMark is navRow with mark, when it is set, after the title. extra holds
// search-only texts, such as a model family name. It reports whether the row shows.
func navRowMark(c *ui.Context, key, title, note, value string, mark *ui.Color, open func(), extra ...string) bool {
	return navRowWith(c, key, title, note, value, func() {
		if mark != nil {
			statusDot(c, *mark)
		}
	}, open, extra...)
}

// navRowWith is navRow with what after draws behind the title.
func navRowWith(c *ui.Context, key, title, note, value string, after, open func(), extra ...string) bool {
	if !settingsSearchShowsWith(extra, title, note, value) {
		return false
	}
	t := c.Theme()
	k := tok(t)
	row := inGroup(c, ui.ButtonBase(c.Key(key)).Label(title).Gap(px(t, sp3)).AlignItems(ui.Center).Justify(ui.Start))
	if row.Hovered() {
		row.Background(k.RowHover)
	}
	row.Children(func() {
		rowText(c).Grow(1).Gap(px(t, 2)).Children(func() {
			ui.Row(c).Gap(px(t, 6)).AlignItems(ui.Center).MinWidth(0).Children(func() {
				settingsName(c, title).SingleLine().Ellipsis("…").MinWidth(0)
				after()
			})
			if note != "" {
				settingsCaption(c, note)
			}
		})
		if value != "" {
			settingsName(c, value).FontSize(px(t, fsCaption)).TextColor(k.Text2).SingleLine().Ellipsis("…").MinWidth(0).MaxWidth(px(t, 260))
		}
		ui.Icon(c, icons.AltArrowRight.Linear).Size(px(t, 13), px(t, 13)).TextColor(k.Text3).Shrink(0)
	})
	if row.Clicked() {
		open()
	}
	return true
}
