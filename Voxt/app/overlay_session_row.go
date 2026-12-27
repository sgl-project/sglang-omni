package main

// Rewrite and Task cards share numbered tabs and a fixed add button.
// Double-click a tab to rename it.

import (
	"slices"
	"strconv"
	"strings"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/icons"
	"github.com/sgl-project/sglang-omni/Voxt/internal/overlay/layout"
)

// sessionChipViewState is one session on the session row. Its number is
// its place in the row.
type sessionChipViewState struct {
	CanNewTask bool   `json:"can_new_task,omitempty"` // The first chip carries the row action.
	ID         int    `json:"id"`
	Task       bool   `json:"task,omitempty"`
	TaskID     string `json:"task_id,omitempty"`
	Tone       string `json:"tone,omitempty"`
	Title      string `json:"title,omitempty"`
	Full       string `json:"full,omitempty"` // the whole title, when Title is cut
	Current    bool   `json:"current,omitempty"`
	Renaming   bool   `json:"renaming,omitempty"`
}

// sessionBarH is the room under the chips for the row's scroll bar.
const sessionChipH, sessionChipNameW, sessionBarH = 18, 140, 10

func sessionCardSessionsHeight(card *sessionCardViewState) int {
	if card != nil && len(card.Sessions) > 0 {
		return layout.CardSessionsH
	}
	return 0
}

type sessionRowActions interface {
	switchSession(id int)
	switchTaskSession(id string)
	newSession()
	newRewriteSession()
	newTaskSession()
	deleteSession(id int)
	askClearSessions()
	renameSession(id int)
	nameSession(id int, name string)
}

// Ordinary sessions precede tasks. Clearing never removes a task.
func canClearSessions(chips []sessionChipViewState) bool {
	return len(chips) > 1 && !chips[1].Task
}

type taskStrip struct {
	actions         taskPanelActions
	local           *tasksLocalUI
	handle          func(ui.Element) bool
	locked, sending bool
}

func sessionRow(context *ui.Context, chips []sessionChipViewState, top float32, actions sessionRowActions, local *answerCardUI, tasks *taskStrip) bool {
	if len(chips) == 0 {
		return false
	}
	ui.Row(context).Height(sessionChipH).Shrink(0).Margin(top, resultCloseSpace, 0, 0).Gap(8).AlignItems(ui.Start).Children(func() {
		// Taller than the chips: the scroll bar lies in the gap under
		// them, not over them.
		ui.ScrollHorizontal(context.Key("ov-sessions")).Grow(1).Height(sessionChipH + sessionBarH).AlignItems(ui.Start).Shrink(1).MinWidth(0).Label(i18n.T("Sessions")).Children(func() {
			ui.Row(context).Height(sessionChipH).Gap(4).AlignItems(ui.Center).Children(func() {
				onTask := slices.ContainsFunc(chips, func(ch sessionChipViewState) bool { return ch.Task && ch.Current })
				for index, chip := range chips {
					if chip.Task {
						sessionChip(context.Key("task-"+chip.TaskID), index+1, chip, actions, local, onTask, tasks)
					} else {
						sessionChip(context.Key(chip.ID), index+1, chip, actions, local, onTask, tasks)
					}
				}
			})
		})
		if chips[0].CanNewTask {
			sessionAddMenu(context.Key("ov-session-new"), &local.sessionAddOpen, actions, tasks == nil || !tasks.locked && !tasks.sending)
		} else if sessionChipButton(context.Key("ov-session-new"), i18n.T("New session"), icons.Add) {
			actions.newSession()
		}
	})
	return true
}

// sessionChip draws one session.
func sessionChip(context *ui.Context, number int, chip sessionChipViewState, actions sessionRowActions, local *answerCardUI, onTask bool, tasks *taskStrip) {
	title := chip.Title
	if title == "" {
		title = i18n.T("New session")
	}
	if tasks != nil && chip.TaskID != "" && chip.TaskID == tasks.local.renameTaskID {
		taskTabEditor(context, tasks.local, tasks.actions, chip.TaskID, title, tasks.locked, sessionChipH)
		return
	}
	if chip.Renaming {
		// The field starts empty over the automatic title, so typing needs
		// no clearing first; nothing typed gives that title back.
		input := ui.TextInputBase(context.Key("name"), &local.sessionName).Label(i18n.T("Session title")).Placeholder(title).
			Width(sessionChipNameW).Height(sessionChipH).Padding(0, 8).Radius(sessionChipH / 2).FontSize(layout.CardHintSize).
			TextColor(ovInk(context, 0.88)).Background(ovInk(context, 0.16)).Shrink(0).AutoFocus()
		if input.Submitted() {
			actions.nameSession(chip.ID, local.sessionName)
		}
		return
	}
	tip := i18n.T("Switch to session %d", number)
	background, line, text := ovInk(context, 0.06), ovInk(context, 0.1), tok(context.Theme()).Text2
	if chip.Current {
		tip = i18n.T("Double-click to rename")
		background, line, text = ovInk(context, 0.2), ovInk(context, 0.28), ovInk(context, 0.88)
	}
	if chip.Task {
		tip = title
	}
	if chip.Full != "" {
		tip = chip.Full
	}
	// Reserve the close target on both cards so selecting a tab never shifts its neighbours.
	removable := chip.Current && !chip.Task
	closable := tasks != nil && chip.TaskID != "" && chip.Tone != toneWork && chip.Tone != toneNeed && !tasks.locked && !tasks.sending
	row := ui.Row(context).Height(sessionChipH).Radius(sessionChipH/2).Background(background).Border(1, line).AlignItems(ui.Center).Shrink(0)
	if chip.Current && local.sessionShown != chip.ID {
		// Once, when the session becomes the current one: in every
		// frame it would keep the row from scrolling away from it.
		local.sessionShown = chip.ID
		row.ScrollIntoView()
	}
	row.Children(func() {
		right := float32(2)
		if chip.TaskID == "" && chip.Task {
			right = 7
		}
		var button ui.Element
		if tasks != nil && tasks.locked {
			button = ui.Box(context.Key("locked-tab"))
		} else {
			button = ui.ButtonBase(context.Key("go"))
		}
		button.Height(sessionChipH).Padding(0, right, 0, 7).Center().Label(i18n.T("Session %d", number)).Tooltip(tip).Checked(chip.Current)
		button.Children(func() {
			if chip.Tone != "" {
				ui.Row(context).Gap(4).AlignItems(ui.Center).Children(func() {
					toneMark(context, tok(context.Theme()), chip.Tone, 11)
					cardLabel(context, strconv.Itoa(number)+" "+title, text).SingleLine()
				})
			} else {
				cardLabel(context, strconv.Itoa(number)+" "+title, text).SingleLine()
			}
		})
		clicked := button.Clicked()
		if tasks != nil {
			if button.DoubleClicked() && !tasks.locked {
				tasks.local.renamePress = chip.TaskID
			}
			clicked = tasks.handle(button) && !tasks.locked
			if clicked && !tasks.sending && chip.TaskID != "" && tasks.local.renamePress == chip.TaskID {
				tasks.local.renameTaskID, tasks.local.taskName, tasks.local.taskNameFocused = chip.TaskID, "", false
				tasks.local.focusDraft = false
				context.Invalidate()
			}
		}
		switch {
		case chip.Task:
			if clicked && !chip.Current {
				actions.switchTaskSession(chip.TaskID)
			}
		case button.DoubleClicked() && !onTask:
			actions.renameSession(chip.ID)
		case clicked && !chip.Current:
			actions.switchSession(chip.ID)
		}
		if closable {
			close := ui.ButtonBase(context.Key("close-task")).Size(16, 16).Radius(8).Center().Label(i18n.T("Close task tab")).Tooltip(i18n.T("Close task tab"))
			if button.Hovered() || close.Hovered() || close.Pressed() {
				close.Children(func() { ui.Icon(context, icons.Close.Linear).Size(9, 9).TextColor(text) })
			}
			if close.Clicked() {
				tasks.actions.closeTaskTab(chip.TaskID)
			}
		}
		if !removable {
			if !closable && (!chip.Task || chip.TaskID != "") {
				ui.Box(context).Size(16, 16).Shrink(0)
			}
			return
		}
		remove := ui.ButtonBase(context.Key("x")).Size(sessionChipH-4, sessionChipH-4).Margin(0, 2, 0, 0).Radius((sessionChipH - 4) / 2).Center().
			Label(i18n.T("Delete session %d", number)).Tooltip(i18n.T("Delete session %d", number))
		if remove.Hovered() {
			remove.Background(ovInk(context, 0.16))
		}
		if remove.Children(func() {
			ui.Icon(context, icons.Close.Linear).Size(9, 9).TextColor(text)
		}).Clicked() {
			actions.deleteSession(chip.ID)
		}
	})
}

func sessionChipButton(context *ui.Context, label string, icon icons.Icon) bool {
	button := ui.ButtonBase(context).Size(sessionChipH, sessionChipH).Radius(sessionChipH / 2).Center().Shrink(0).Label(label).Tooltip(label)
	background := ovInk(context, 0.06)
	if button.Hovered() {
		background = ovInk(context, 0.16)
	}
	return button.Background(background).Children(func() {
		ui.Icon(context, icon.Linear).Size(12, 12).TextColor(tok(context.Theme()).Text2)
	}).Clicked()
}

// sessionMarked is the pill's scene text with the session before it
// ("Session 2 · Mail"); number 0: the scene alone. A bare "#2" read as
// noise (wall 147).
func sessionMarked(number int, scene string) string {
	switch {
	case number == 0:
		return scene
	case scene == "":
		return i18n.T("Session %d", number)
	}
	return i18n.T("Session %d", number) + " · " + scene
}

func pillSceneLabel(pill *sessionPillViewState) string {
	var parts []string
	if pill.Session > 0 {
		parts = append(parts, i18n.T("Session %d", pill.Session))
	}
	if pill.SceneLabel != "" {
		parts = append(parts, i18n.T("App enhancement: %s", pill.SceneLabel))
	}
	return strings.Join(parts, ", ")
}

// The same + on both cards opens a choice without switching sessions.
func sessionAddMenu(c *ui.Context, open *bool, actions sessionRowActions, enabled bool) {
	k := sessionCardColors(c.Theme())
	size, glyph := float32(sessionChipH), float32(12)

	if !enabled {
		*open = false
	}
	label := i18n.T("New session")
	plus := ui.ButtonBase(c.Key("plus")).Label(label).Tooltip(label).Size(size, size).Radius(size / 2).Center().Shrink(0).Disabled(!enabled)
	ink := k.Text70
	switch {
	case !enabled:
		ink = k.Text3
	case *open || plus.Hovered():
		plus.Background(k.Accent.Alpha(.18))
		ink = k.Accent
	default:
		plus.Background(ovInk(c, .06))
	}
	plus.Children(func() { ui.Icon(c, icons.Add.Linear).Size(glyph, glyph).TextColor(ink) })
	if plus.Clicked() {
		*open = !*open
	}
	ui.PopoverBase(c, plus, open, func(surface ui.Element) {
		surface.Margin(5, 0, 0, 0).Radius(10).Background(popAt(k, .94)).Border(1, k.PopLine).Shadow(0, 4, 14, 0, k.Shade(.24))
		ui.Column(c).Padding(4).Gap(2).Children(func() {
			option := func(key, label string, icon icons.Icon, run func()) {
				row := ui.ButtonBase(c.Key(key)).Label(label).Height(27).MinWidth(110).Padding(0, 8).Radius(7)
				color := k.Text
				if row.Pressed() {
					row.Background(k.Accent)
					color = k.OnAccent
				} else if row.Hovered() {
					row.Background(k.Accent.Alpha(.20))
				}
				row.Children(func() {
					ui.Row(c).Gap(7).AlignItems(ui.Center).Fill().Children(func() {
						ui.Icon(c, icon.Linear).Size(14, 14).TextColor(color)
						cardRow(c, label).TextColor(color)
					})
				})
				if row.Clicked() {
					*open = false
					run()
				}
			}
			option("rewrite", i18n.T("New rewrite"), icons.VoxtRewrite, actions.newRewriteSession)
			option("task", i18n.T("New task"), tasksIcon, actions.newTaskSession)
		})
	})
}
