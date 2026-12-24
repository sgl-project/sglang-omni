package main

import (
	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/overlay/layout"
)

func taskStopButton(c *ui.Context) bool {
	button := ui.ButtonBase(c).Size(layout.CardBtn, layout.CardBtn).Radius(layout.CardBtn / 2).Center().Shrink(0).
		Label(i18n.T("Stop")).Tooltip(i18n.T("Stop task") + " (⌘.)")
	fill := c.Theme().Accent
	if button.Hovered() {
		fill = c.Theme().AccentHover
	}
	return button.Background(fill).Children(func() {
		ui.Box(c).Size(10, 10).Radius(2).Background(c.Theme().AccentText)
	}).Clicked()
}

func taskSendButton(c *ui.Context, draft *taskDraftViewState, ready bool) bool {
	if draft.Voice != nil {
		return cardPrimary(c.Key("send"), i18n.T("Send"), i18n.T("Send (Enter)"), ready)
	}
	return primaryButton(c.Key("send"), i18n.T("Send")).Disabled(!ready).Clicked()
}

// taskQuestionsButtons are Don't answer and Send.
func taskQuestionsButtons(c *ui.Context, task string, ask *taskAskViewState, actions tasksActions, keys bool) {
	k := tok(c.Theme())
	ui.Row(c.Key("answer-buttons-" + ask.ID)).Gap(8).AlignItems(ui.Center).Shrink(0).Children(func() {
		if len(ask.Questions) > 1 {
			ui.Text(c, i18n.T("%d of %d answered", ask.Answered, len(ask.Questions))).FontSize(12).TextColor(k.Text3).SingleLine()
		}
		ui.Spacer(c)
		if ui.Button(c.Key("dont-answer"), i18n.T("Don't answer")).Clicked() {
			actions.declineTask(task, ask.ID)
		}
		send := primaryButton(c.Key("send-answers"), "").Label(i18n.T("Send the answers")).Disabled(ask.Answered == 0)
		send.Children(func() { keyedLabel(c, i18n.T("Send"), "⏎", keys) })
		if send.Clicked() {
			actions.sendTaskAnswers(task, ask.ID)
		}
	})
}
