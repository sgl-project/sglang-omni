package main

// The card that offers to record a detected meeting, where the system
// shows its notifications: at the top right on a Mac, at the bottom right
// above the taskbar on Windows. Its window is meeting_ask_window.go's.

import (
	"runtime"

	"github.com/egoist/mygo"
	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/icons"
	"github.com/sgl-project/sglang-omni/Voxt/internal/overlay/layout"
)

const (
	meetingAskFaceW    = 344
	meetingAskFaceH    = 12 + meetingAskButtonsY + meetingCardBtnH + 12
	meetingAskButtonsY = meetingCardTitleH + 2 + meetingCardSubH + 10 // under the padding
	meetingAskMenuW    = 240
	meetingAskMenuY    = 12 + meetingAskButtonsY + meetingCardBtnH + 4
	meetingAskBadge    = 34
	meetingAskTop      = 8  // under the menu bar
	meetingAskBottom   = 12 // above the taskbar
)

// meetingAskAtBottom: the card sits at the bottom right, where Windows
// shows its notifications, and its menu opens upward (tests set it).
var meetingAskAtBottom = runtime.GOOS == "windows"

type meetingAskActions interface {
	startDetectedMeeting()
	dismissMeetingAsk()
	toggleMeetingAskMenu()
	chooseMeetingAskMenu(id string)
}

// meetingAskHeight is the window's: the face, or down to its open menu's
// end (at the bottom: the menu over the face).
func meetingAskHeight(state meetingAskViewState) int {
	height := meetingAskFaceH
	if state.MenuOpen {
		if meetingAskAtBottom {
			height += meetingAskMenuUp(state)
		} else {
			height = max(height, meetingAskMenuY+meetingAskMenuH(state))
		}
	}
	return height + 2*layout.Pad
}

func meetingAskMenuH(state meetingAskViewState) int {
	return len(state.Menu)*meetingMenuRowH + 2*meetingMenuPad
}

// meetingAskMenuUp is how much higher the window reaches for a menu that
// opens upward: the menu and its gap to the face.
func meetingAskMenuUp(state meetingAskViewState) int { return meetingAskMenuH(state) + 4 }

func meetingAskFrame(area mygo.Rectangle, state meetingAskViewState) mygo.Rectangle {
	frame := mygo.Rectangle{
		X: area.X + area.Width - meetingCardRight - meetingAskFaceW - layout.Pad, Y: area.Y + meetingAskTop - layout.Pad,
		Width: meetingAskFaceW + 2*layout.Pad, Height: meetingAskHeight(state),
	}
	if meetingAskAtBottom {
		// The face's bottom stays put as the menu opens above it.
		frame.Y = area.Y + area.Height - meetingAskBottom + layout.Pad - frame.Height
	}
	return frame
}

func meetingAskContent(state func() meetingAskViewState, actions meetingAskActions, style func() meetingOverlayFaceStyle) mygo.Content {
	return hudContent(func(c *ui.Context) {
		meetingAskView(c, state(), actions, style())
	})
}

func meetingAskView(c *ui.Context, state meetingAskViewState, actions meetingAskActions, style meetingOverlayFaceStyle) {
	c.SetTheme(overlayTheme(style.palette, style.dark))
	defer c.Root().Background(ui.Transparent)
	if !state.Visible {
		return
	}
	k := tok(c.Theme())
	menuUp := 0 // the face's offset down, under a menu that opens upward
	if state.MenuOpen && meetingAskAtBottom {
		menuUp = meetingAskMenuUp(state)
	}
	ui.Column(c.Key("ask")).Fill().Padding(layout.Pad+float32(menuUp), layout.Pad, layout.Pad).Children(func() {
		face := faceStyle(c, ui.Row(c.Key("ask-face")), meetingCardRadius, style.alpha).Height(meetingAskFaceH).Shrink(0).
			Padding(12-layout.Border, 12-layout.Border, 12-layout.Border, 14-layout.Border).Gap(12).AlignItems(ui.Start).Label(state.Title)
		face.Children(func() {
			ui.Box(c).Size(meetingAskBadge, meetingAskBadge).Radius(9).Background(k.Accent.Alpha(.16)).Center().Shrink(0).Children(func() {
				icon := icons.Videocamera
				if state.Captions {
					icon = icons.Subtitles
				}
				ui.Icon(c, icon.Linear).Size(16, 16).TextColor(k.AccentInk).Shrink(0)
			})
			ui.Column(c).Grow(1).MinWidth(0).Children(func() {
				cardRow(c, state.Title).FontWeight(600).FixedLineHeight(meetingCardTitleH).SingleLine()
				cardNote(c, state.Detail).FixedLineHeight(meetingCardSubH).SingleLine().Ellipsis("…").Margin(2, 0, 10)
				ui.Row(c).Gap(6).AlignItems(ui.Center).Children(func() {
					if meetingCardIconButton(c.Key("ask-more"), icons.MenuDots, i18n.T("More options"), k.Ink(.7)).Width(24).Checked(state.MenuOpen).Clicked() {
						actions.toggleMeetingAskMenu()
					}
					ui.Box(c).Grow(1)
					if meetingCardButton(c.Key("ask-no"), nil, i18n.T("Not now"), meetingButtonPlain).Clicked() {
						actions.dismissMeetingAsk()
					}
					if meetingCardButton(c.Key("ask-start"), nil, state.Start, meetingButtonPrimary).Clicked() {
						actions.startDetectedMeeting()
					}
				})
			})
		})
	})
	if !state.MenuOpen {
		return
	}
	menuTop := float32(layout.Pad + meetingAskMenuY)
	if meetingAskAtBottom {
		menuTop = layout.Pad
	}
	ui.Column(c.Key("ask-menu")).Absolute().Left(layout.Pad+14+meetingAskBadge+12).Top(menuTop).Width(meetingAskMenuW).
		Padding(meetingMenuPad).Radius(9).Background(k.Pop).Shadow(0, 0, 0, hairline, k.PopLine).Shadow(0, 12, 36, 0, k.Shade(.5)).Children(func() {
		for _, item := range state.Menu {
			if meetingMenuRow(c.Key("ask-item-"+item.ID), nil, item.Label, "", false, false).Clicked() {
				actions.chooseMeetingAskMenu(item.ID)
			}
		}
	})
}

const overlayCloseSize = 22

// overlayCloseButton sits on the card's top corner, half outside
// it, in the shadow's margin.
func overlayCloseButton(c *ui.Context, label string, right bool, dismiss func()) {
	k := tok(c.Theme())
	offset := float32(layout.Pad) - overlayCloseSize/2 + 2
	button := ui.ButtonBase(c.Key("ask-close")).Absolute().Top(offset).Size(overlayCloseSize, overlayCloseSize).
		Radius(overlayCloseSize/2).Center().Label(label).Tooltip(label).Border(hairline, k.PopLine)
	if right {
		button.Right(offset)
	} else {
		button.Left(offset)
	}
	fill := popAt(k, 1)
	if button.Hovered() {
		fill = k.Fill.Over(fill)
	}
	if button.Background(fill).Children(func() {
		ui.Icon(c, icons.Close.Linear).Size(11, 11).TextColor(tok(c.Theme()).Text).Shrink(0)
	}).Clicked() {
		dismiss()
	}
}
