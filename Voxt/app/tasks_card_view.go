package main

// A task's card, drawn alike on the Tasks page and in the task panel: its
// head, its body (which scrolls in the panel) and its foot, with the
// buttons or the field for the user's next words. The colours are the
// theme's: the page's, or the panel's dark one.

import (
	"cmp"
	"strconv"
	"strings"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/icons"
)

// toneColor is the colour of a tone, Voxt's own (tasks-ux.md 5.1): the
// accent for a task that works or needs the user, red for failed, grey
// for the others, which their marks tell apart.
func toneColor(k *tokens, tone string) ui.Color {
	switch tone {
	case toneWork, toneNeed:
		return k.Accent
	case toneFail:
		return k.Danger
	case toneStop:
		return k.Text3
	}
	return k.Text2
}

// toneMark is a tone's mark: a dot for a task that works, needs the user
// or was stopped, a speech bubble for one that waits for the next word, a
// red circle for failed.
func toneMark(c *ui.Context, k *tokens, tone string, size float32) {
	var icon icons.Icon
	switch tone {
	case toneWait:
		icon = icons.ChatRoundLine
	case toneFail:
		icon = icons.DangerCircle
	default:
		statusDot(c, toneColor(k, tone))
		return
	}
	ui.Icon(c, icon.Bold).Size(size, size).TextColor(toneColor(k, tone)).Shrink(0)
}

// taskCardHead is what the user asked and how the task is.
func taskCardHead(c *ui.Context, task *taskViewState) {
	k := tok(c.Theme())
	ui.Text(c, task.Title).FontWeight(600).MaxLines(3).Ellipsis("…").Selectable().Shrink(0)
	ui.Row(c.Key("status")).Gap(6).AlignItems(ui.Center).Shrink(0).Children(func() {
		toneMark(c, k, task.Tone, 13)
		status := task.Status
		if task.StepOf != "" && task.Tone == toneWork {
			status = task.StepOf
		}
		if task.Running {
			status += " · " + task.Time
		}
		ui.Text(c, status).FontSize(12).TextColor(k.Text2).SingleLine()
	})
}

// taskTurns are the earlier turns, above what taskCardBody shows, which
// begins at now (the previous frame's sizes).
func taskTurns(c *ui.Context, task *taskViewState) (now float32) {
	if len(task.Turns) == 0 {
		return 0
	}
	turns := ui.Column(c.Key("turns")).Gap(taskCardGap)
	turns.Children(func() {
		for i, turn := range task.Turns {
			taskEarlier(c.Key("turn-"+strconv.Itoa(i)), &turn)
		}
	})
	return turns.Bounds().H + taskCardGap
}

// taskCardGap is between the parts of a card's middle.
const taskCardGap = 10

// taskCardBody is the turn of now, between the head and the foot. keys: the card has
// the keyboard, and current is the question the number keys answer.
func taskCardBody(c *ui.Context, task *taskViewState, actions tasksActions, local *tasksLocalUI, keys bool, current int) {
	k := tok(c.Theme())
	for _, said := range task.Words {
		ui.Text(c, said).FontWeight(600).Selectable()
	}
	for i := range task.Asks {
		if ask := &task.Asks[i]; len(ask.Questions) > 0 {
			taskQuestionsBlock(c, task.ID, ask, actions, local, current, keys)
		} else {
			taskPermissionBlock(c, ask, local)
		}
	}
	if task.Note != "" {
		ui.Text(c, task.Note).FontSize(12.5).TextColor(k.Text2).Selectable() // what is missing, above what it did
	}
	taskAnswerBlock(c, &task.taskAnswerViewState, k.Text, 0)
	taskFixLine(c, "problem", task.ID, task.Problem, actions)
	if len(task.Asks) == 0 {
		taskProgressBlock(c, task, local)
	}
	taskFilesBlock(c, task, actions)
}

// taskAnswerBlock is an answer: what it gives to use in a box of its own,
// of so many lines (0: all), between the words around it.
func taskAnswerBlock(c *ui.Context, answer *taskAnswerViewState, color ui.Color, lines int) {
	if answer.Lead != "" {
		ui.Text(c, answer.Lead).TextColor(color).Selectable()
	}
	if answer.Give != "" {
		give := ui.Text(c.Key("give"), answer.Give).Padding(10, 12).Radius(8).Background(tok(c.Theme()).Text3.Alpha(0.12)).Selectable()
		if answer.Code {
			give.Font("monospace").FontSize(12)
		}
		if lines > 0 {
			give.MaxLines(lines).Ellipsis("…")
		}
	}
	if answer.Rest != "" {
		ui.Text(c, answer.Rest).TextColor(color).Selectable()
	}
}

// taskEarlier is an earlier turn of the conversation: what the user said,
// and the answer they got.
func taskEarlier(c *ui.Context, turn *taskTurnViewState) {
	k := tok(c.Theme())
	ui.Column(c).Gap(6).Opacity(0.75).Children(func() {
		if turn.Said != "" {
			ui.Text(c, turn.Said).FontWeight(600).Selectable()
		}
		if turn.Note != "" {
			ui.Text(c, turn.Note).FontSize(12.5).TextColor(k.Text2).Selectable()
		}
		taskAnswerBlock(c, &turn.taskAnswerViewState, k.Text2, 12)
	})
}

// taskCardFoot is the card's buttons or, while the draft is for this
// task, the field for the user's next words. What it left running stands
// above them: in sight, however long the answer is.
func taskCardFoot(c *ui.Context, task *taskViewState, draft *taskDraftViewState, actions tasksActions, local *tasksLocalUI, keys bool) {
	taskServicesBlock(c, task, actions)
	if len(task.Asks) > 0 {
		// Under the content, always in sight however long it is.
		if ask := &task.Asks[0]; len(ask.Questions) > 0 {
			taskQuestionsButtons(c, task.ID, ask, actions, keys)
		} else {
			taskPermissionButtons(c, task.ID, ask, actions, keys)
		}
	}
	if draft.To != task.ID {
		if len(task.Asks) == 0 {
			taskButtons(c, task, actions, local, keys)
		}
		return
	}
	taskDraftField(c, draft, i18n.T("Say or type it"), actions, local, func() {
		// The same words, for a task of their own.
		label := i18n.T("Make it a new task")
		if strings.TrimSpace(local.draft) == "" {
			label = i18n.T("Cancel")
		}
		if linkButton(c.Key("new-task"), label).Clicked() {
			actions.talkToTask("")
		}
	})
}

func taskServicesBlock(c *ui.Context, task *taskViewState, actions tasksActions) {
	k := tok(c.Theme())
	if task.ServiceProblem != "" {
		ui.Row(c.Key("services-problem")).Shrink(0).Gap(8).AlignItems(ui.Center).Children(func() {
			ui.Text(c, task.ServiceProblem).FontSize(12.5).TextColor(k.Warning).Grow(1).MinWidth(0)
			if len(task.Services) == 0 && linkButton(c.Key("retry"), i18n.T("Retry")).Clicked() {
				actions.checkTaskServices(task.ID, nil)
			}
		})
	}
	if len(task.Services) == 0 {
		return
	}
	ui.Scroll(c.Key("services")).MaxHeight(108).Shrink(0).Children(func() {
		ui.Column(c).Gap(4).Children(func() {
			ui.Text(c, i18n.T("Background services")).FontSize(12).TextColor(k.Text2)
			for _, service := range task.Services {
				ui.Row(c.Key("service-" + strconv.Itoa(service.PID))).Gap(8).AlignItems(ui.Center).Children(func() {
					ui.Text(c, service.Name).FontSize(12.5).SingleLine().Ellipsis("…").Grow(1).MinWidth(0)
					ui.Text(c, i18n.T("PID %d", service.PID)).FontSize(12).TextColor(k.Text2).Shrink(0)
					label := i18n.T("Stop")
					if task.StoppingPID == service.PID {
						label = i18n.T("Stopping…")
					}
					button := ui.Button(c.Key("stop-service"), label).Label(i18n.T("Stop process %d", service.PID))
					if button.Disabled(task.StoppingPID != 0).Clicked() {
						actions.checkTaskServices(task.ID, &service)
					}
				})
			}
		})
	})
}

// taskDraftField is the one draft, wherever it shows: the words, what
// keeps them from going, what goes along, and Send. Enter sends, Shift
// Enter breaks the line. left is what stands beside Send.
func taskDraftField(c *ui.Context, draft *taskDraftViewState, placeholder string, actions tasksActions, local *tasksLocalUI, left func()) {
	t := c.Theme()
	k := tok(t)
	if draft.Folder != "" {
		ui.Text(c.Key("folder"), draft.Folder).FontSize(12).TextColor(k.Text2).Selectable()
	}
	for i := range draft.Blocks {
		taskFixLine(c, "block-"+draft.Blocks[i].Action, "", &draft.Blocks[i], actions)
	}
	ready := draft.Ready && strings.TrimSpace(local.draft) != ""
	field := ui.TextArea(c.Key("draft"), &local.draft).Label(i18n.T("Task")).Placeholder(placeholder).Lines(2, 8).Disabled(draft.Sending)
	field.OnTextKey(func(key ui.TextKey) bool {
		if key.Key != ui.KeyEnter || key.Mods != 0 && key.Mods != ui.Cmd {
			return false
		}
		if ready {
			actions.sendTask()
		}
		return true
	})
	if local.focusDraft {
		local.focusDraft = false
		field.Focus()
		field.ScrollIntoView()
	}
	if local.draftSel != nil {
		field.SetTextSelection(local.draftSel[0], local.draftSel[1])
		if field.Focused() {
			local.draftSel = nil // it took: the user's own moves from now on
		}
	}
	if draft.Selection != "" {
		ui.Row(c.Key("selection")).Gap(px(t, 4)).AlignItems(ui.Center).Children(func() {
			ui.Text(c, draft.Selection).FontSize(12).TextColor(k.Text2).SingleLine().Ellipsis("…").MinWidth(0)
			if iconButton(c.Key("drop"), icons.Close, i18n.T("Take it out")).Disabled(draft.Sending).Clicked() {
				actions.dropTaskSelection()
			}
		})
		if draft.SelectionCut != "" {
			ui.Text(c.Key("selection-cut"), draft.SelectionCut).FontSize(12).TextColor(k.Warning)
		}
	}
	taskFixLine(c, "send-problem", "", draft.Problem, actions)
	ui.Row(c.Key("draft-foot")).Gap(px(t, sp2)).AlignItems(ui.Center).Shrink(0).Children(func() {
		left()
		ui.Spacer(c)
		if primaryButton(c.Key("send"), i18n.T("Send")).Disabled(!ready).Clicked() {
			actions.sendTask()
		}
	})
}

// taskButtons are what the user can do with a task: stop one that works,
// or take its answer and go on. The keys work, and show, while the card
// has the keyboard; r and c also while the pointer is on the panel.
func taskButtons(c *ui.Context, task *taskViewState, actions tasksActions, local *tasksLocalUI, keys bool) {
	followUp := i18n.T("Follow up")
	if task.HasDraft {
		followUp = i18n.T("Review draft")
	}
	ui.Row(c.Key("buttons")).Gap(8).AlignItems(ui.Center).Shrink(0).Wrap().Children(func() {
		if task.Running {
			if task.Tone == toneStop {
				return // it stops
			}
			if ui.Button(c.Key("say"), followUp).Clicked() {
				actions.talkToTask(task.ID)
			}
			stop := ui.Button(c.Key("stop"), "").Label(i18n.T("Stop"))
			stop.Children(func() { keyedLabel(c, i18n.T("Stop"), "⌘.", keys) })
			if stop.Clicked() || keys && c.Shortcut(ui.Cmd, ui.KeyPeriod) {
				actions.stopTask(task.ID)
			}
			return
		}
		strong := primaryButton // one a card: the first that shows
		if task.Problem != nil && task.CanContinue {
			strong = ui.Button // it would fail again: what solves the problem comes first (taskFixLine)
		}
		button := func(key, label, hint string, shown bool, act func(), shortcuts ...ui.Key) {
			if !shown {
				return
			}
			b := strong(c.Key(key), "").Label(label)
			strong = ui.Button
			b.Children(func() { keyedLabel(c, label, hint, keys) })
			clicked := b.Clicked()
			for _, shortcut := range shortcuts {
				clicked = keys && c.Shortcut(0, shortcut) || clicked
			}
			if clicked {
				act()
			}
		}
		copyLabel := i18n.T("Copy")
		if local.copied == task.ID {
			copyLabel = i18n.T("Copied")
		}
		button("continue", i18n.T("Continue"), "", task.CanContinue, func() { actions.continueTask(task.ID) })
		say := func(shown bool) {
			button("say", followUp, "", shown, func() { actions.talkToTask(task.ID) })
		}
		say(task.Reports)
		button("insert", i18n.T("Insert"), "r", task.CanInsert, func() { actions.insertTaskAnswer(task.ID) }, ui.KeyR, ui.KeyEnter)
		button("copy", copyLabel, "c", task.Give != "", func() { actions.copyTaskAnswer(task.ID) }, ui.KeyC)
		strong = ui.Button
		say(!task.Reports)
	})
}

// taskProgressBlock is how far a task that works is: a bar of its plan,
// the item it is on, its last step with that step's time, and what it
// said last; Details opens its plan and every step.
func taskProgressBlock(c *ui.Context, task *taskViewState, local *tasksLocalUI) {
	if task.StepOf+task.Now+task.Step+task.Progress+task.DetailsLine == "" {
		return
	}
	t := c.Theme()
	k := tok(t)
	ui.Column(c.Key("progress")).Gap(6).Children(func() {
		if task.StepOf != "" {
			ui.Box(c.Key("bar")).Height(3).Radius(1.5).Background(k.Text3.Alpha(0.35)).Children(func() {
				ui.Box(c).Height(3).Radius(1.5).Background(k.Accent).WidthPercent(max(task.Fraction*100, 4))
			})
		}
		if task.Now != "" {
			ui.Text(c, task.Now).FontWeight(600).Selectable()
		}
		if task.Step != "" {
			ui.Row(c.Key("step")).Gap(8).AlignItems(ui.Start).Children(func() {
				ui.Text(c, task.Step).FontSize(12.5).TextColor(k.Text2).Grow(1).MinWidth(0).MaxLines(2).Ellipsis("…")
				if task.StepTime != "" {
					ui.Text(c, task.StepTime).FontSize(12.5).TextColor(k.Text3).SingleLine().Shrink(0)
				}
			})
		}
		if task.Progress != "" { // what it said last: with a stopped task too
			ui.Row(c.Key("said")).Gap(8).AlignItems(ui.Stretch).Children(func() {
				ui.Box(c).Width(2).Radius(1).Background(k.Text3.Alpha(0.5)).Shrink(0)
				ui.Text(c, task.Progress).FontSize(12.5).TextColor(k.Text2).Grow(1).MinWidth(0).MaxLines(3).Ellipsis("…").Selectable()
			})
		}
		if task.DetailsLine == "" || !disclosure(c.Key("details"), task.DetailsLine, local, "details/"+task.ID) {
			return
		}
		ui.Column(c.Key("details-list")).Gap(4).Children(func() {
			for i, todo := range task.Todos {
				dot := k.Text3
				switch todo.Status {
				case "completed":
					dot = k.Success
				case "in_progress":
					dot = k.Accent
				}
				ui.Row(c.Key("todo-" + strconv.Itoa(i))).Gap(6).AlignItems(ui.Center).Children(func() {
					statusDot(c, dot)
					ui.Text(c, todo.Text).FontSize(12).TextColor(k.Text2).Grow(1).MinWidth(0)
				})
			}
			for i, step := range task.Details {
				ui.Text(c.Key("detail-"+strconv.Itoa(i)), step).Font("monospace").FontSize(11).TextColor(k.Text3).MaxLines(2).Ellipsis("…").Selectable()
			}
		})
	})
}

// disclosure is a line that opens what is under it, and reports whether
// it is open; local keeps that by key.
func disclosure(c *ui.Context, label string, local *tasksLocalUI, key string) bool {
	mark := " ›"
	if local.open[key] {
		mark = " ⌄"
	}
	if ui.ButtonBase(c).Justify(ui.Start).AlignSelf(ui.Start).Label(label).Children(func() {
		ui.Text(c, label+mark).FontSize(12).TextColor(tok(c.Theme()).Text3).SingleLine().Ellipsis("…")
	}).Clicked() {
		if local.open == nil {
			local.open = map[string]bool{}
		}
		local.open[key] = !local.open[key]
	}
	return local.open[key]
}

// taskPermissionBlock is a request for a permission: what it would do,
// where, and the command or what it writes a click away (open at once
// when it has a warning).
func taskPermissionBlock(c *ui.Context, ask *taskAskViewState, local *tasksLocalUI) {
	k := tok(c.Theme())
	line := k.Accent
	if ask.Warning != "" {
		line = k.Danger
	}
	ui.Column(c.Key("ask-"+ask.ID)).Padding(12).Gap(8).Radius(10).Border(1, line.Alpha(0.7)).Background(line.Alpha(0.06)).Children(func() {
		ui.Text(c, ask.Sentence).FontWeight(600).Selectable()
		ui.Row(c.Key("where")).Gap(6).AlignItems(ui.Center).Children(func() {
			ui.Icon(c, icons.FolderOpen.Linear).Size(14, 14).TextColor(k.Text2).Shrink(0)
			ui.Text(c, ask.Where).FontSize(12.5).TextColor(k.Text2).Grow(1).MinWidth(0).Selectable()
		})
		show := i18n.T("Show the command")
		if ask.Writes != "" {
			show = i18n.T("Show what it writes")
		}
		if ask.Warning != "" || disclosure(c.Key("show-command"), show, local, "command/"+ask.ID) {
			what := ui.Text(c.Key("what"), ask.Writes+ask.Command).FontSize(12).Padding(8).Radius(6).Background(k.Text3.Alpha(0.14)).MaxLines(12).Ellipsis("…").Selectable()
			if ask.Writes == "" {
				what.Font("monospace").FontSize(11.5)
			}
			// Harness's reason speaks of sandboxes and workspaces: last in
			// what opens, for whoever wants it.
			if ask.Reason != "" && ask.Reason != ask.Sentence {
				ui.Text(c.Key("reason"), ask.Reason).FontSize(12).TextColor(k.Text3).MaxLines(4).Ellipsis("…").Selectable()
			}
		}
		if ask.Warning != "" {
			ui.Text(c, ask.Warning).FontSize(12.5).TextColor(k.Danger)
		}
	})
}

// taskPermissionButtons are a request's Don't allow and Allow once. With
// the keyboard ⌘⏎ allows and Esc refuses; Enter alone does nothing, so a
// slip of the hand allows nothing.
func taskPermissionButtons(c *ui.Context, task string, ask *taskAskViewState, actions tasksActions, keys bool) {
	ui.Row(c.Key("buttons-" + ask.ID)).Gap(8).AlignItems(ui.Center).Shrink(0).Children(func() {
		ui.Spacer(c)
		deny := ui.Button(c.Key("deny"), "").Label(i18n.T("Don't allow"))
		deny.Children(func() { keyedLabel(c, i18n.T("Don't allow"), "Esc", keys) })
		strong := primaryButton
		if ask.Warning != "" {
			strong = recordButton // with no limits: the colour of what cannot be undone
		}
		allow := strong(c.Key("allow"), "").Label(i18n.T("Allow once")).Disabled(ask.Checking)
		allow.Children(func() { keyedLabel(c, i18n.T("Allow once"), "⌘⏎", keys) })
		switch {
		case deny.Clicked() || keys && c.Shortcut(0, ui.KeyEscape):
			actions.replyTask(task, ask.ID, false)
		case !ask.Checking && (allow.Clicked() || keys && c.Shortcut(ui.Cmd, ui.KeyEnter)):
			actions.replyTask(task, ask.ID, true)
		}
	})
}

// digitKeys are 1 to 9, the keys of a question's options.
var digitKeys = [...]ui.Key{ui.Key1, ui.Key2, ui.Key3, ui.Key4, ui.Key5, ui.Key6, ui.Key7, ui.Key8, ui.Key9}

// keyedLabel is a button's label, with the key that presses it while the
// card has the keyboard.
func keyedLabel(c *ui.Context, label, key string, keys bool) {
	ui.Row(c).Gap(6).AlignItems(ui.Center).Children(func() {
		ui.Text(c, label).SingleLine()
		if keys && key != "" {
			ui.Text(c, key).FontSize(11).Opacity(0.55).SingleLine()
		}
	})
}

// taskQuestionsBlock is what Harness asks: each question with its options
// numbered, and a field for an answer in the user's own words. current is
// the question the number keys answer, when the card has the keyboard.
// One question with options is answered by its option; several go
// together with Send. Don't answer tells Harness to take the safe way.
func taskQuestionsBlock(c *ui.Context, task string, ask *taskAskViewState, actions tasksActions, local *tasksLocalUI, current int, keys bool) {
	t := c.Theme()
	k := tok(t)
	ui.Column(c.Key("ask-"+ask.ID)).Padding(12).Gap(10).Radius(10).Border(1, k.Accent.Alpha(0.7)).Background(k.Accent.Alpha(0.06)).Children(func() {
		for qi, question := range ask.Questions {
			ui.Column(c.Key("question-" + question.ID)).Gap(6).Children(func() {
				ui.Text(c, question.Text).FontWeight(600).Selectable()
				for oi, option := range question.Options {
					chosen := option.Chosen
					number := strconv.Itoa(oi + 1)
					row := ui.ButtonBase(c.Key("option-"+option.Label)).Justify(ui.Start).AlignItems(ui.Start).Padding(7, 10).Radius(8).Label(option.Label).
						Border(1, k.Text3.Alpha(0.35)).Background(k.Text3.Alpha(0.08))
					if chosen {
						row.Border(1, k.Accent).Background(k.Accent.Alpha(0.16))
					} else if row.Hovered() {
						row.Background(k.Text3.Alpha(0.16))
					}
					row.Children(func() {
						ui.Row(c).Gap(8).AlignItems(ui.Start).Grow(1).MinWidth(0).Children(func() {
							if oi < 9 {
								ui.Text(c, number).FontSize(11).FontWeight(600).TextColor(k.Text2).Padding(1, 5).Radius(4).Background(k.Text3.Alpha(0.2)).Shrink(0)
							}
							ui.Column(c).Gap(2).Grow(1).MinWidth(0).Children(func() {
								ui.Text(c, option.Label)
								if option.Detail != "" {
									ui.Text(c, option.Detail).FontSize(12).TextColor(k.Text2)
								}
							})
						})
					})
					picked := row.Clicked()
					if keys && qi == current && oi < 9 && c.Shortcut(0, digitKeys[oi]) {
						picked = true
					}
					if picked {
						actions.chooseTaskOption(task, ask.ID, question.ID, option.Label)
					}
				}
				placeholder := i18n.T("Your answer")
				if len(question.Options) > 0 {
					placeholder = i18n.T("Or type your own")
				}
				field := ui.TextAreaBase(c.Key("typed"), local.typedFor(task+"/"+ask.ID+"/"+question.ID)).Label(placeholder).Placeholder(placeholder).
					Lines(1, 3).Padding(6, 8).Radius(6).Background(k.Text3.Alpha(0.1))
				field.OnTextKey(func(key ui.TextKey) bool {
					if key.Key == ui.KeyEnter && (key.Mods == 0 || key.Mods == ui.Cmd) {
						actions.sendTaskAnswers(task, ask.ID)
						return true
					}
					return false
				})
			})
		}
	})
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

// taskFilesBlock are the files a task changed in its folder, each a click
// from Finder, with what happened to it.
func taskFilesBlock(c *ui.Context, task *taskViewState, actions tasksActions) {
	k := tok(c.Theme())
	if len(task.Files) > 0 {
		ui.Column(c.Key("files")).Gap(2).Children(func() {
			n := len(task.Files)
			ui.Text(c, i18n.N(n, "%d file changed", "%d files changed", n)).FontSize(12).TextColor(k.Text2)
			for i, file := range task.Files {
				if i == taskFilesMax {
					ui.Text(c, i18n.T("+%d", n-taskFilesMax)).FontSize(12).TextColor(k.Text2)
					break
				}
				row := ui.ButtonBase(c.Key("file-"+file.Path)).Justify(ui.Start).Padding(4, 6).Radius(6).Label(file.Path)
				if row.Hovered() {
					row.Background(k.Text3.Alpha(0.14))
				}
				row.Children(func() {
					ui.Row(c).Gap(8).AlignItems(ui.Center).Grow(1).MinWidth(0).Children(func() {
						ui.Icon(c, icons.Notes.Linear).Size(14, 14).TextColor(k.Text2).Shrink(0)
						name := file.Path
						if file.To != "" {
							name += " → " + file.To
						}
						ui.Text(c, name).FontSize(12.5).SingleLine().Ellipsis("…").Grow(1).MinWidth(0)
						ui.Text(c, taskFileKind(file.Kind)).FontSize(11).TextColor(k.Text2).Padding(1, 6).Radius(5).Background(k.Text3.Alpha(0.14)).Shrink(0)
					})
				})
				if row.Clicked() {
					actions.showTaskFile(task.ID, cmp.Or(file.To, file.Path))
				}
			}
		})
	}
}

// taskFilesMax is how many changed files the card lists.
const taskFilesMax = 6

// taskFileKind says what happened to a file, in a word.
func taskFileKind(kind string) string {
	switch kind {
	case "new":
		return i18n.T("New file")
	case "moved":
		return i18n.T("Moved")
	case "deleted":
		return i18n.T("Deleted")
	}
	return i18n.T("Changed")
}
