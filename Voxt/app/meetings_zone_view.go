package main

import (
	"strconv"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/icons"
)

// meetingTranscriptRow is one row of the transcript under the details'
// top: a video zone's header (zone > 0) or a line (seg).
type meetingTranscriptRow struct {
	zone int
	seg  int
}

// meetingTranscriptRows lays the lines out with a header before each
// video zone's block; a closed zone hides the video's lines and keeps what
// the participants said meanwhile.
func meetingTranscriptRows(state *meetingDetailViewState, open map[string]bool) []meetingTranscriptRow {
	rows := make([]meetingTranscriptRow, 0, len(state.Segments)+len(state.Zones))
	headed := map[int]bool{}
	for i, s := range state.Segments {
		if s.Block > 0 && !headed[s.Block] {
			headed[s.Block] = true
			rows = append(rows, meetingTranscriptRow{zone: s.Block, seg: -1})
		}
		if s.Zone > 0 && !open[meetingZoneKey(state.ID, state.Zones[s.Zone-1].StartMS)] {
			continue
		}
		rows = append(rows, meetingTranscriptRow{seg: i})
	}
	return rows
}

func meetingZoneKey(id string, startMS int64) string {
	return id + "/zone/" + strconv.FormatInt(startMS, 10)
}

// meetingZoneHeader is a video zone's header: a click opens or closes its
// lines; Not a video takes the zone back.
func meetingZoneHeader(c *ui.Context, state meetingDetailViewState, zone meetingZoneViewState, local *meetingDetailLocalUI, actions meetingsActions) {
	t := c.Theme()
	colors := tok(t)
	if !zone.Confirmed {
		ui.Column(c).Gap(px(t, sp2)).Padding(px(t, sp2)).Children(func() {
			sectionTitleText(c, zone.Title)
			caption(c, i18n.T("Review this interval before marking it as video. Meeting voices may be mixed in."))
			ui.Row(c).Gap(px(t, sp2)).Children(func() {
				if ui.Button(c.Key("mt-zone-confirm-"+strconv.Itoa(zone.Number)), i18n.T("Mark as video")).Clicked() {
					actions.confirmMeetingZone(state.ID, zone.StartMS)
				}
				if ghostButton(c.Key("mt-zone-dismiss-"+strconv.Itoa(zone.Number)), i18n.T("Not a video")).Clicked() {
					actions.dismissMeetingZone(state.ID, zone.StartMS)
				}
			})
		})
		return
	}
	key := meetingZoneKey(state.ID, zone.StartMS)
	open := local.openZones[key]
	ui.Row(c).Gap(px(t, sp2)).AlignItems(ui.Center).Children(func() {
		mark := icons.AltArrowRight
		if open {
			mark = icons.AltArrowDown
		}
		button := ui.ButtonBase(c.Key("mt-zone-" + strconv.Itoa(zone.Number))).Grow(1).Padding(px(t, sp2)).Gap(px(t, sp2)).AlignItems(ui.Center).Justify(ui.Start).
			Radius(px(t, radiusControl)).Background(colors.Hover).Label(zone.Title)
		if button.Hovered() {
			button.Background(colors.Pressed)
		}
		if button.Clicked() {
			if local.openZones == nil {
				local.openZones = map[string]bool{}
			}
			local.openZones[key] = !open
		}
		button.Children(func() {
			ui.Icon(c, mark.Linear).Size(px(t, 14), px(t, 14)).TextColor(colors.Text3)
			ui.Text(c, zone.Title).FontWeight(600).TextColor(colors.Text2)
			ui.Text(c, i18n.T("%d lines from the video", zone.Lines)).FontSize(px(t, fsCaption)).TextColor(colors.Text3)
		})
		if ghostButton(c.Key("mt-zone-undo-"+strconv.Itoa(zone.Number)), i18n.T("Not a video")).Shrink(0).Clicked() {
			actions.dismissMeetingZone(state.ID, zone.StartMS)
		}
	})
}
