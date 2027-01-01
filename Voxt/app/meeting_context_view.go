package main

import (
	"cmp"
	"strings"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/icons"
)

// meetingContextRow opens the sheet for a context, whose text it shows.
func meetingContextRow(c *ui.Context, title, label, empty, text string, open func()) {
	t := c.Theme()
	k := tok(t)
	groupCard(c).Shrink(0).Children(func() {
		row := ui.ButtonBase(c.Key("mt-context")).Label(label).FillWidth().Gap(px(t, sp3)).Padding(px(t, 9), px(t, 14)).AlignItems(ui.Center).Justify(ui.Start)
		if row.Hovered() {
			row.Background(k.RowHover)
		}
		row.Children(func() {
			rowText(c).Grow(1).Gap(px(t, 2)).Children(func() {
				ui.Text(c, title).SingleLine()
				caption(c, cmp.Or(strings.Join(strings.Fields(text), " "), empty)).SingleLine().Ellipsis("…").MinWidth(0)
			})
			if text == "" {
				ui.Text(c, i18n.T("None")).FontSize(px(t, fsCaption)).TextColor(k.Text2).SingleLine().Shrink(0)
			}
			ui.Icon(c, icons.AltArrowRight.Linear).Size(px(t, 13), px(t, 13)).TextColor(k.Text3).Shrink(0)
		})
		if row.Clicked() {
			open()
		}
	})
}

// meetingContextSheet edits the next meeting's context, or the open one's.
func meetingContextSheet(c *ui.Context, state *meetingsViewState, actions meetingsActions, local *labSheetUI) {
	sheet := labSheetViewState{ID: local.id, Title: i18n.T("Context for this meeting")}
	switch detail := state.Detail; {
	case !local.open:
		return
	case local.id == nextMeetingContextID:
		sheet.Title, sheet.Text = i18n.T("Context for the next meeting"), state.NextContext
		sheet.Sub = i18n.T("Topic, names and terms. The next meeting takes it, then this is cleared")
	case detail == nil || detail.Loading || detail.ID != local.id:
		return
	case detail.Live:
		sheet.Text, sheet.Sub = detail.Context, i18n.T("Topic, names and terms. Used for the rest of this meeting, with your dictionary")
	default:
		sheet.Text, sheet.Sub = detail.Context, i18n.T("Topic, names and terms. Reprocess or correct the transcript to use a change")
	}
	labTextSheet(c, &sheet, local, func(id, text string) {
		if id == nextMeetingContextID {
			actions.setNextMeetingContext(text)
		} else {
			actions.setMeetingContext(id, text)
		}
	}, nil)
}
