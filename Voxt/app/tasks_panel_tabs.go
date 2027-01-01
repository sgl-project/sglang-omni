package main

import (
	"strconv"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/icons"
)

func taskTabEditor(c *ui.Context, local *tasksLocalUI, actions taskPanelActions, taskID, title string, locked bool, height float32) {
	field := ui.TextInputBase(c.Key("rename-"+taskID), &local.taskName).
		Label(i18n.T("Task title")).Placeholder(title).Width(sessionChipNameW).Height(height).
		Padding(0, 8).Radius(8).FontSize(13).TextColor(ovInk(c, 0.94)).
		Background(ovInk(c, 0.16)).Shrink(0).AutoFocus()
	switch {
	case c.Shortcut(0, ui.KeyEscape), locked, local.taskNameFocused && !field.Focused():
		local.renameTaskID = ""
	case field.Submitted():
		local.renameTaskID = ""
		actions.nameTask(taskID, local.taskName)
	case field.Focused():
		local.taskNameFocused = true
	}
	if local.renameTaskID == "" {
		c.Invalidate()
	}
}

func panelTabs(c *ui.Context, state *taskPanelViewState, actions taskPanelActions, local *tasksLocalUI, k *tokens, locked bool, handle func(ui.Element) bool) {
	ui.ScrollHorizontal(c.Key("tabs")).Height(48).Shrink(1).MinWidth(0).Label(i18n.T("Sessions")).Children(func() {
		ui.Row(c).Gap(8).AlignItems(ui.Center).Children(func() {
			// Without sessions, Tabs is populated only for multiple tasks
			// or a task alongside a new draft.
			multiple := len(state.Tabs) > 0
			number := 0
			tab := func(id int, title, tip, label string, current bool, tone, taskID string) bool {
				number++
				if taskID != "" && taskID == local.renameTaskID {
					taskTabEditor(c, local, actions, taskID, title, locked, 30)
					return false
				}
				if multiple {
					title = strconv.Itoa(number) + " " + title
				}
				closable := taskID != "" && tone != toneWork && tone != toneNeed && !locked && !state.Draft.Sending
				right := float32(6)
				if closable {
					right = 1
				}
				// A disabled button discards drags too. While recording, keep
				// the tab as a drag surface without advertising a click action.
				var button ui.Element
				if locked {
					button = ui.Box(c.Key(id)).Label(label)
				} else {
					button = ui.ButtonBase(c.Key(id)).Label(label).Checked(current)
				}
				button.Height(48).Padding(0, right, 0, 6).Center().Shrink(0).Tooltip(tip)
				if current && local.sessions.sessionShown != id {
					local.sessions.sessionShown = id
					button.ScrollIntoView()
				}
				button.Children(func() {
					ui.Row(c).Gap(4).AlignItems(ui.Center).Children(func() {
						if tone == toneNeed || tone == toneFail {
							toneMark(c, k, tone, 12)
						}
						name := ui.Text(c, title).FontSize(13).SingleLine().Ellipsis("…").MaxWidth(130).TextColor(tok(c.Theme()).Text2)
						if current {
							name.FontWeight(600).TextColor(ovInk(c, 0.88))
						}
					})
					if current {
						ui.Box(c).Absolute().Left(5).Right(right - 1).Bottom(0).Height(2).Radius(1).Background(k.Accent)
					}
				})
				if closable {
					closeButton := ui.ButtonBase(c.Key("close-tab-"+taskID)).Margin(0, 0, 0, -8).Size(20, 20).Radius(10).Center().Label(i18n.T("Close task tab")).Tooltip(i18n.T("Close task tab"))
					if button.Hovered() || closeButton.Hovered() || closeButton.Pressed() {
						closeButton.Children(func() { ui.Icon(c, icons.Close.Linear).Size(13, 13).TextColor(tok(c.Theme()).Text2) })
					}
					if closeButton.Clicked() {
						actions.closeTaskTab(taskID)
					}
				}
				// DoubleClicked arrives on press. Wait for release so a drag
				// never opens the editor.
				if !locked && button.DoubleClicked() {
					local.renamePress = taskID
				}
				clicked := handle(button)
				if clicked && local.renamePress == taskID && taskID != "" && !locked && !state.Draft.Sending {
					local.renameTaskID, local.taskName, local.taskNameFocused = taskID, "", false
					local.focusDraft = false
					c.Invalidate()
				}
				return clicked && !locked && !current
			}
			for i, t := range state.Tabs {
				if tab(i+1, t.Text, t.Text, t.Text, t.Current, t.Tone, t.ID) {
					actions.panelShowTask(t.ID)
				}
			}
			if state.Card == nil || len(state.Tabs) == 0 {
				title, id, tone := i18n.T("New task"), "", ""
				if state.Card != nil {
					id = state.Card.ID
					if state.Card.Running {
						tone = toneWork
					}
					title = state.SingleTitle
					if title == "" {
						title = i18n.T("Task")
					}
				}
				tab(-1, title, title, title, true, tone, id)
			}
		})
	})
	if state.Card != nil && cardIconButton(c.Key("new"), i18n.T("New task"), i18n.T("New task"), icons.Add, !locked && !state.Draft.Sending) {
		actions.newPanelTask()
	}
	ui.Spacer(c)
	if state.Card != nil && state.Card.Result != nil && state.Card.Result.edit != nil && state.Card.Result.edit.editing {
		return
	}
	if local.renameTaskID != "" || len(state.Sessions) > 0 || !state.Focused || locked || state.Drafting {
		return
	}
	for i, tab := range state.Tabs {
		if !tab.Current {
			continue
		}
		if i > 0 && c.Shortcut(0, ui.KeyLeft) {
			actions.panelShowTask(state.Tabs[i-1].ID)
		}
		if i+1 < len(state.Tabs) && c.Shortcut(0, ui.KeyRight) {
			actions.panelShowTask(state.Tabs[i+1].ID)
		}
	}
}
