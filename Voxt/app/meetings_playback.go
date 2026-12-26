package main

// Meeting detail playback controls and clickable transcript rows.

import (
	"strconv"
	"strings"
	"time"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/icons"
)

// meetingPlaybackBar plays the recording: Play, where it is, a track a click seeks on, and its length.
func meetingPlaybackBar(c *ui.Context, state meetingPlaybackViewState, meetingID string, actions meetingsActions) {
	if !state.Available {
		return
	}
	t := c.Theme()
	k := tok(t)
	ui.Row(c.Key("mt-player")).Gap(px(t, sp2)).AlignItems(ui.Center).Shrink(0).Children(func() {
		icon, label := icons.Play, i18n.T("Play")
		if state.Playing {
			icon, label = icons.Pause, i18n.T("Pause")
		}
		if iconButton(c.Key("mt-playback"), icon, label).Clicked() {
			actions.toggleMeetingPlayback(meetingID)
		}
		position := state.PositionText
		if position == "" {
			position = "0:00"
		}
		caption(c, position).FontFeatures("tnum").SingleLine()
		if state.LengthMS > 0 {
			width := px(t, 160)
			at := min(1, float32(state.PositionMS)/float32(state.LengthMS))
			track := ui.Box(c.Key("mt-track")).Width(width).Height(px(t, 16)).Justify(ui.Center)
			track.Children(func() {
				ui.Box(c).Height(px(t, 4)).Radius(px(t, 2)).Background(k.Ink(.12)).Clip().Children(func() {
					ui.Box(c).Height(px(t, 4)).Width(width * at).Background(k.Accent)
				})
			})
			if x, _, ok := track.PointerPosition(); ok && track.Clicked() {
				actions.seekMeetingPlayback(meetingID, int64(min(1, max(0, x/width))*float32(state.LengthMS)))
			}
			caption(c, state.LengthText).FontFeatures("tnum").SingleLine()
		}
	})
}

// meetingSegment is a transcript line: when, who and what; a click plays from its start.
func meetingSegment(c *ui.Context, row meetingSegmentViewState, query string, highlight int, meetingID, font string, growing bool, actions meetingsActions) {
	t := c.Theme()
	k := tok(t)
	line := ui.ButtonBase(c.Key("mt-seg-"+strconv.Itoa(row.Index))).Padding(px(t, 7), px(t, 10)).Gap(px(t, 10)).AlignItems(ui.Start).Radius(px(t, 7)).
		Label(strings.TrimSpace(row.TimeText + " " + row.Speaker))
	switch {
	case row.Index == highlight:
		line.Background(k.AccentSoft)
	case line.Hovered():
		line.Background(k.Ink(.04))
	}
	if line.Clicked() {
		actions.seekMeetingPlayback(meetingID, row.StartMS)
	}
	line.Children(func() {
		ui.Text(c, row.TimeText).FontSize(px(t, 12)).TextColor(k.Ink(.34)).FontFeatures("tnum").Width(px(t, 44)).Shrink(0).Margin(px(t, 1), 0, 0)
		if row.Speaker != "" {
			ui.Text(c, row.Speaker).FontWeight(600).TextColor(speakerColor(row.SpeakerID, t.Dark)).SingleLine().Ellipsis("…").Width(px(t, 86)).Shrink(0)
		}
		ui.Column(c).Grow(1).MinWidth(0).Gap(px(t, 3)).LineHeight(1.5).Children(func() {
			ui.Row(c).AlignItems(ui.End).Children(func() {
				readingFont(markedText(c, row.Text, query, -1).MinWidth(0), font)
				if growing {
					liveCaret(c)
				}
			})
			if row.Translation != "" {
				ui.Row(c).Gap(px(t, 6)).AlignItems(ui.Stretch).Children(func() {
					ui.Box(c).Width(px(t, 2)).Background(k.Ink(.15)).Shrink(0)
					readingFont(markedText(c, row.Translation, query, -1).FontSize(px(t, fsCaption)).TextColor(k.Ink(.55)).Grow(1).MinWidth(0), font)
				})
			}
		})
	})
}

// liveCaret blinks after the last line of a transcript that still grows.
func liveCaret(c *ui.Context) {
	t := c.Theme()
	const half = 500 * time.Millisecond
	now := time.Duration(c.Now().UnixNano())
	caret := ui.Box(c.Key("live-caret")).Size(px(t, 1.5), px(t, 14)).Margin(0, 0, px(t, 3), px(t, 2)).Background(tok(t).AccentInk).Shrink(0)
	if now/half%2 == 1 {
		caret.Opacity(0)
	}
	c.After(half - now%half)
}
