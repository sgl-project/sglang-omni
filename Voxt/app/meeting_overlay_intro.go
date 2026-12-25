package main

// The first meeting's introduction to the card's three modes, in place of
// its text. The meeting is being recorded meanwhile.

import (
	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/overlay/layout"
)

const (
	meetingIntroPadX   = 12
	meetingIntroRowPad = 7
	meetingIntroRowH   = 2*meetingIntroRowPad + meetingCardTitleH + meetingCardSubH
	meetingIntroRowGap = 2
	meetingIntroGap    = 8
	meetingIntroH      = meetingCardTitleH + 2 + meetingCardSubH + meetingIntroGap +
		3*meetingIntroRowH + 2*meetingIntroRowGap + meetingIntroGap + meetingCardBtnH + 12
)

func meetingCardIntro(c *ui.Context, state meetingOverlayViewState, actions meetingOverlayActions) {
	k := tok(c.Theme())
	title := i18n.T("Voxt records in three ways")
	ui.Column(c.Key("mt-intro")).Shrink(0).Padding(0, meetingIntroPadX-layout.Border, 12-layout.Border).Label(title).Children(func() {
		ui.Column(c).Gap(2).Padding(0, meetingCardPadX-meetingIntroPadX).Children(func() {
			cardRow(c, title).FontWeight(600).FixedLineHeight(meetingCardTitleH).SingleLine().Ellipsis("…")
			cardNote(c, i18n.T("It picked one for you. Switch now, or later in ⋯")).FixedLineHeight(meetingCardSubH).SingleLine().Ellipsis("…")
		})
		ui.Column(c).Gap(meetingIntroRowGap).Margin(meetingIntroGap, 0).Role(ui.RoleRadioGroup).Label(i18n.T("How to record")).Children(func() {
			for _, mode := range state.Modes {
				row := ui.ButtonBase(c.Key("mt-intro-"+mode.ID)).Height(meetingIntroRowH).Padding(0, 8).Gap(10).Radius(8).AlignItems(ui.Center).Justify(ui.Start).Shrink(0).
					Role(ui.RoleRadio).Checked(mode.Selected).Label(mode.Title + ". " + mode.Hint)
				ink := k.Ink(.6)
				if mode.Selected {
					ink = k.AccentInk
					row.Background(k.Accent.Alpha(.1))
				} else {
					buttonFace(row, ui.Color{}, k.Ink(.06), k.Ink(.1))
				}
				if row.Children(func() {
					ui.Icon(c, meetingModeIcon(mode.ID).Linear).Size(16, 16).TextColor(ink).Shrink(0)
					ui.Column(c).Grow(1).MinWidth(0).Children(func() {
						cardRow(c, mode.Title).FontWeight(600).FixedLineHeight(meetingCardTitleH).SingleLine().Ellipsis("…")
						cardNote(c, mode.Hint).FixedLineHeight(meetingCardSubH).SingleLine().Ellipsis("…")
					})
				}).Clicked() {
					actions.pickMeetingIntro(mode.ID)
				}
			}
		})
		ui.Row(c).Justify(ui.End).Children(func() {
			if meetingCardButton(c.Key("mt-intro-done"), nil, i18n.T("Got it"), meetingButtonPrimary).Clicked() {
				actions.closeMeetingIntro()
			}
		})
	})
}
