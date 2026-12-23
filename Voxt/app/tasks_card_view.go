package main

// A task's card, drawn alike on the Tasks page and in the task panel: its
// head, its body (which scrolls in the panel) and its foot, with the
// buttons or the field for the user's next words. The colours are the
// theme's: the page's, or the panel's dark one.

import (
	"cmp"
	"strconv"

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
	ui.Text(c, task.Title).FontWeight(600).MaxLines(3).Ellipsis("…").Selectable().Shrink(0)
	taskCardStatus(c, task)
}

func taskCardStatus(c *ui.Context, task *taskViewState) {
	k := tok(c.Theme())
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
func taskTurns(c *ui.Context, task *taskViewState, actions tasksActions) (now float32) {
	if len(task.Turns) == 0 {
		return 0
	}
	turns := ui.Column(c.Key("turns")).Gap(taskCardGap)
	turns.Children(func() {
		for i, turn := range task.Turns {
			taskEarlier(c.Key("turn-"+strconv.Itoa(i)), &turn, actions)
		}
	})
	return turns.Bounds().H + taskCardGap
}

// taskCardGap is between the parts of a card's middle.
const taskCardGap = 10

// taskCardBody is the turn of now, between the head and the foot. keys: the card has
// the keyboard, and current is the question the number keys answer.
func taskCardBody(c *ui.Context, task *taskViewState, actions tasksActions, local *tasksLocalUI, keys bool, current int, tools func()) {
	k := tok(c.Theme())

	// The fixed buttons and keyboard shortcuts act on the first request only.
	if len(task.Asks) > 0 {
		if len(task.Asks) > 1 {
			ui.Text(c, i18n.T("Pending requests: %d · Review one at a time", len(task.Asks))).FontSize(12).TextColor(k.Text2)
		}
		if ask := &task.Asks[0]; len(ask.Questions) > 0 {
			taskQuestionsBlock(c, task.ID, ask, actions, local, current, keys)
		} else {
			taskPermissionBlock(c, task.ID, ask, local, actions)
		}
	}
	if task.Note != "" {
		ui.Text(c, task.Note).FontSize(12.5).TextColor(k.Text2).Selectable() // what is missing, above what it did
	}
	taskAnswerBlock(c, actions, &task.taskAnswerViewState, k.Text, tools)
	taskFixLine(c, "problem", task.ID, task.Problem, actions)
	if len(task.Asks) == 0 {
		taskProgressBlock(c, task, local)
	}
	taskFilesBlock(c, task, actions)
	taskUndoBlock(c, task, actions, &local.undo)
	if task.HasVersions && linkButton(c.Key("versions"), i18n.T("Show previous versions")).AlignSelf(ui.Start).Clicked() {
		actions.showTaskVersions(task.ID)
	}
}

// taskAnswerBlock is an answer: what it gives to use in a box of its own,
// between the words around it.
func taskAnswerBlock(c *ui.Context, actions tasksActions, answer *taskAnswerViewState, color ui.Color, tools func()) {
	if answer.Lead != "" {
		taskReplyText(c, answer.Lead, actions).TextColor(color)
	}
	if answer.dev != nil {
		developerBlock(c, answer.dev, actions, tools)
	} else if answer.inline != nil {
		ui.Row(c.Key("inline-reply")).AlignItems(ui.Start).Gap(6).Children(func() {
			taskInlineView(c, answer.inline.parts, color, actions)
			if answer.Result != nil && len(answer.Result.Previews) == 1 {
				taskCopyLink(c, answer.Result.Previews[0].URL, actions)
			}
			if tools != nil {
				tools()
			}
		})
	} else if answer.Result != nil {
		ui.Row(c.Key("result-row")).AlignItems(ui.Start).Gap(6).Children(func() {
			taskResultView(c, answer.Result, color, actions)
			if tools != nil {
				tools()
			}
		})
	} else if answer.Give != "" {
		reply := ui.Row(c.Key("reply")).AlignItems(ui.Start).Gap(6)
		if tools == nil {
			reply.Padding(10, 12).Radius(8).Background(tok(c.Theme()).Text3.Alpha(0.12))
		}
		reply.Children(func() {
			var give ui.Element
			if answer.Code {
				give = ui.Text(c.Key("give"), answer.Give).Selectable()
			} else {
				give = taskReplyText(c.Key("give"), answer.Give, actions)
			}
			give.Grow(1).MinWidth(0)
			if tools != nil {
				give.FontSize(15).TextColor(color)
			}
			if answer.Code {
				give.Font("monospace").FontSize(12)
			}
			if tools != nil {
				tools()
			}
		})
	}
	if answer.Rest != "" {
		taskReplyText(c, answer.Rest, actions).TextColor(color)
	}
}

// taskEarlier is an earlier turn of the conversation: what the user said,
// and the answer they got.
func taskEarlier(c *ui.Context, turn *taskTurnViewState, actions tasksActions) {
	k := tok(c.Theme())
	ui.Column(c).Gap(6).Opacity(0.75).Children(func() {
		for _, said := range turn.Words {
			panelRequest(c, said, k)
		}
		taskAnswerBlock(c, actions, &turn.taskAnswerViewState, k.Text2, nil)
	})
}

// taskCardFoot is the card's buttons or, while the draft is for this
// task, the field for the user's next words. What it left running stands
// above them: in sight, however long the answer is.
func taskCardFoot(c *ui.Context, task *taskViewState, draft *taskDraftViewState, actions tasksActions, local *tasksLocalUI, keys bool) {
	if task.Result != nil && task.Result.edit != nil && task.Result.edit.editing {
		keys = false
	}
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
		taskFollowUpControls(c, draft, actions, local.draft)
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
				if service.url != "" {
					ui.Row(c.Key(service.url + strconv.Itoa(service.PID))).AlignItems(ui.Center).Gap(6).Children(func() {
						ui.Link(c.Key("url"), service.url, service.url).Grow(1).MinWidth(0).FontSize(13)
						taskCopyLink(c, service.url, actions)
					})
				}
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

// Keyboard actions require focus, except r and c while the pointer is on the panel.
func taskButtons(c *ui.Context, task *taskViewState, actions tasksActions, local *tasksLocalUI, keys bool) {
	followUp := i18n.T("Follow up")
	if task.HasDraft {
		followUp = i18n.T("Review draft")
	} else if task.CanContinue {
		followUp = i18n.T("Add instructions")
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
			if key == "say" && task.CanContinue && !task.HasDraft {
				b.Border(1, tok(c.Theme()).G[5])
				if !b.Hovered() && !b.Pressed() {
					b.Background(ovInk(c, 0.08))
				}
			}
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
		button("continue", i18n.T("Resume task"), "", task.CanContinue, func() { actions.continueTask(task.ID) })
		say := func(shown bool) {
			button("say", followUp, "", shown, func() { actions.talkToTask(task.ID) })
		}
		say(task.Reports)
		button("insert", i18n.T("Insert"), "r", task.CanInsert, func() { actions.insertTaskAnswer(task.ID) }, ui.KeyR, ui.KeyEnter)
		button("copy", copyLabel, "c", task.Give != "", func() { actions.copyTaskAnswer(task.ID) }, ui.KeyC)
		button("notes", i18n.T("Add to Notes…"), "", task.canShareNote(), func() {
			actions.shareTaskNote(task.ID, task.copyText())
		})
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
		key := "details/" + task.ID
		wasOpen := local.open[key]
		if task.DetailsLine == "" || !disclosure(c.Key("details"), task.DetailsLine, local, key) {
			return
		}
		details := ui.Column(c.Key("details-list")).Gap(4)
		if !wasOpen {
			details.ScrollIntoView()
		}
		details.Children(func() {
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
				ui.Text(c.Key("detail-"+strconv.Itoa(i)), step).FontSize(12).TextColor(k.Text2).SingleLine().Ellipsis("…").Selectable()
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
// where, and the proposed changes. Keep warnings above long previews.
func taskPermissionBlock(c *ui.Context, task string, ask *taskAskViewState, local *tasksLocalUI, actions tasksActions) {
	k := tok(c.Theme())
	line := k.Accent
	if ask.Mail != nil {
		line = k.Line
	} else if ask.Warning != "" {
		line = k.Danger
	}
	ui.Column(c.Key("ask-"+ask.ID)).Padding(12).Gap(8).Radius(10).Border(1, line.Alpha(0.7)).Background(line.Alpha(0.06)).Children(func() {
		if ask.Mail != nil {
			taskMailContent(c.Key("mail"), ask.Mail, k.Text, actions, i18n.T("Send this email?"))
		} else {
			ui.Text(c, ask.Sentence).FontWeight(600).Selectable()
		}
		if ask.Where != "" {
			ui.Row(c.Key("where")).Gap(6).AlignItems(ui.Center).Children(func() {
				icon := icons.InfoCircle
				if ask.File {
					icon = icons.FolderOpen
				}
				ui.Icon(c, icon.Linear).Size(14, 14).TextColor(k.Text2).Shrink(0)
				ui.Text(c, ask.Where).FontSize(12.5).TextColor(k.Text2).Grow(1).MinWidth(0).Selectable()
			})
		}
		if ask.Impact != "" && ask.Mail == nil {
			ui.Text(c.Key("impact"), ask.Impact).FontSize(12.5).TextColor(k.Text).Selectable()
		}
		if ask.Warning != "" {
			ui.Text(c, ask.Warning).FontSize(12.5).TextColor(k.Danger)
		}
		if ask.Mail == nil {
			for i, field := range ask.Preview {
				key := "preview/" + ask.ID + "/" + strconv.Itoa(i)
				ui.Text(c.Key(key+"-label"), field.Label).FontSize(12).FontWeight(600).TextColor(k.Text2)
				text := field.Text
				if field.Short != "" && !disclosure(c.Key(key+"-expand"), i18n.T("Show full text"), local, key) {
					text = field.Short
				}
				ui.Text(c.Key(key), text).FontSize(12).Padding(8).Radius(6).Background(k.Text3.Alpha(0.14)).Selectable()
			}
		}
		if ask.SafariOpen {
			if ui.Button(c.Key("download"), i18n.T("Download Chrome")).Clicked() {
				actions.openLink(c.Services(), "https://www.google.com/chrome/")
				actions.replyTask(task, ask.ID, false)
			}
			return
		}
		if ask.MailLogin || ask.BrowserMissing {
			return
		}
		show := i18n.T("Show the command")
		if ask.ToolDetails {
			show = i18n.T("Show request details")
		}
		if ask.ShowCommand || (ask.Warning != "" && !ask.ToolDetails) || disclosure(c.Key("show-command"), show, local, "command/"+ask.ID) {
			ui.Text(c.Key("what"), ask.Command).Font("monospace").FontSize(11.5).Padding(8).Radius(6).Background(k.Text3.Alpha(0.14)).Selectable()
			// Harness's reason speaks of sandboxes and workspaces: last in
			// what opens, for whoever wants it.
			if ask.Reason != "" && ask.Reason != ask.Sentence {
				ui.Text(c.Key("reason"), ask.Reason).FontSize(12).TextColor(k.Text3).MaxLines(4).Ellipsis("…").Selectable()
			}
		}
	})
}

// taskPermissionButtons are a request's Don't allow and Allow once. With
// the keyboard ⌘⏎ allows and Esc refuses; Enter alone does nothing, so a
// slip of the hand allows nothing.
func taskPermissionButtons(c *ui.Context, task string, ask *taskAskViewState, actions tasksActions, keys bool) {
	ui.Row(c.Key("buttons-" + ask.ID)).Gap(8).AlignItems(ui.Center).Shrink(0).Children(func() {
		if ask.Mail != nil {
			ui.Text(c, i18n.T("Allowing sends immediately.")).FontSize(12).TextColor(tok(c.Theme()).Danger).MinWidth(0).Grow(1)
		} else {
			ui.Spacer(c)
		}
		if ask.BrowserMissing {
			download := primaryButton(c.Key("download"), i18n.T("Download Chrome"))
			later := ui.Button(c.Key("later"), i18n.T("Not now"))
			if download.Clicked() {
				actions.openLink(c.Services(), "https://www.google.com/chrome/")
				actions.replyTask(task, ask.ID, false)
			} else if later.Clicked() || keys && c.Shortcut(0, ui.KeyEscape) {
				actions.replyTask(task, ask.ID, false)
			}
			return
		}
		strong := primaryButton
		if ask.Warning != "" && ask.Mail == nil {
			strong = recordButton // with no limits: the colour of what cannot be undone
		}
		label := cmp.Or(ask.Confirm, i18n.T("Allow once"))
		allow := strong(c.Key("allow"), "").Label(label).Disabled(ask.Checking)
		allow.Children(func() { keyedLabel(c, label, "⌘⏎", keys && ask.Confirm == "") })
		no := i18n.T("Don't allow")
		if ask.MailLogin {
			no = i18n.T("Cancel")
		}
		deny := ui.Button(c.Key("deny"), "").Label(no)
		deny.Children(func() { keyedLabel(c, no, "Esc", keys) })
		switch {
		case deny.Clicked() || keys && c.Shortcut(0, ui.KeyEscape):
			actions.replyTask(task, ask.ID, false)
		case !ask.Checking && (allow.Clicked() || ask.Confirm == "" && keys && c.Shortcut(ui.Cmd, ui.KeyEnter)):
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
