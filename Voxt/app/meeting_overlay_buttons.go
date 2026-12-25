package main

import (
	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/icons"
	"github.com/sgl-project/sglang-omni/Voxt/internal/overlay/layout"
)

// The meeting cards' questions and buttons.

// meetingCardAsks is a question in place of the card's text.
func meetingCardAsks(c *ui.Context, question *meetingQuestionViewState, actions meetingOverlayActions) {
	ui.Column(c.Key("mt-ask-"+question.ID)).Shrink(0).Gap(meetingCardAskGap).Padding(0, 12-layout.Border, 12-layout.Border, meetingCardPadX-layout.Border).
		Transition(ui.ElementTransition{Duration: motionQuick, Ease: easeOut, Enter: &ui.Motion{}}).Label(question.Title).Children(func() {
		ui.Column(c).Gap(2).Children(func() {
			cardRow(c, question.Title).FontWeight(600).FixedLineHeight(meetingCardTitleH).SingleLine().Ellipsis("…")
			cardNote(c, question.Detail).FixedLineHeight(meetingCardSubH).SingleLine().Ellipsis("…")
		})
		ui.Row(c).Gap(6).Justify(ui.End).Children(func() {
			if meetingCardButton(c.Key("mt-ask-no"), question.noIcon(), question.No, meetingButtonPlain).Clicked() {
				actions.answerMeetingCard(question.ID, false)
			}
			kind := meetingButtonPrimary
			if question.Danger {
				kind = meetingButtonDanger
			}
			if meetingCardButton(c.Key("mt-ask-yes"), question.yesIcon(), question.Yes, kind).Clicked() {
				actions.answerMeetingCard(question.ID, true)
			}
		})
	})
}

const (
	meetingButtonPlain = iota
	meetingButtonPrimary
	meetingButtonDanger // red words on a plain button
)

// noIcon is the microphone on what goes on recording, nil on Discard.
func (q *meetingQuestionViewState) noIcon() *icons.Icon {
	if q.ID == meetingAskKeep {
		return nil
	}
	return &icons.LineMicrophone
}

// yesIcon is the stop of the card's own control.
func (q *meetingQuestionViewState) yesIcon() *icons.Icon {
	if q.ID == meetingAskQuiet {
		return &icons.LineStop
	}
	return nil
}

// meetingCardButton is a button of the meeting cards, as the main window's.
func meetingCardButton(c *ui.Context, icon *icons.Icon, label string, kind int) ui.Element {
	k := tok(c.Theme())
	button := ui.ButtonBase(c).Height(meetingCardBtnH).Padding(0, 10).Gap(5).Radius(6).Center().Shrink(0).Label(label)
	fill, over, down, ink := k.Ink(.1), k.Ink(.14), k.Ink(.2), k.Text
	switch kind {
	case meetingButtonPrimary:
		fill, over, down, ink = k.Accent, k.AccentHover, k.AccentPressed, k.OnAccent
	case meetingButtonDanger:
		ink = k.Danger
	}
	return buttonFace(button, fill, over, down).Children(func() {
		if icon != nil {
			ui.Icon(c, icon.Linear).Size(13, 13).TextColor(ink).Shrink(0)
		}
		cardRow(c, label).TextColor(ink).SingleLine()
	})
}
