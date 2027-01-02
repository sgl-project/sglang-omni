package main

// The Tasks page (/tasks): the draft of a new task, the settings in a
// line, and the tasks: those at work whole, the others by day as rows.

import (
	"time"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/icons"
)

// tasksActions is what the page and the task panel can do.
type tasksActions interface {
	updateTaskMail(taskMailEdit, bool)
	exportTaskTable([][]string)
	copyTaskTable([][]string)
	runDeveloperCommand(*developerResult)
	openDeveloperPath(*developerResult, string)
	prepareDeveloperFollowUp(string, string)
	taskVideoTitle(string) string
	taskLocalCover(id, path string) (*taskCoverBitmap, bool)
	loadTaskLocalCover(id, path string)
	taskVideoCover(string) (*ui.Bitmap, bool)
	loadTaskVideoCover(string)
	keyActions
	// The draft.
	newPanelTask()
	reviewNewTask()
	editTaskDraft(to string)
	leaveTaskDraft()
	sendTask()
	talkToTask(id string)
	taskMicrophone()
	sendTaskWhenHeard()
	cancelSession()
	dropTaskSelection()
	pickDraftFolder()
	resolveDraftFolder(bool)
	removeTaskInput(string)
	chooseTaskExample(text string)
	fixTask(id, action string)
	chooseTaskModel(id string)
	// A task.
	stopTask(id string)
	continueTask(id string)
	replyTask(id, ask string, allow bool)
	allowTaskFile(id, ask string, folder bool)
	allowTaskMore(id, ask string)
	chooseTaskOption(id, ask, question, label string)
	sendTaskAnswers(id, ask string)
	declineTask(id, ask string)
	insertTaskAnswer(id string)
	copyTaskAnswer(id string)
	copyFeatureText(text string)
	removeTask(id string)
	collapseTaskDraft()
	panelShowTask(id string)
	openLink(services shortcutPromptServices, link string)
	showTaskFolder(id string)
	showTaskFile(id, path string)
	openTaskFile(id, path string)
	copyTaskFilePath(id, path string, nameOnly bool)
	showTaskVersions(id string)
	undoTaskFile(id string, file undoFileViewState)
	checkTaskServices(id string, stop *taskServiceViewState)
	navigate(path string)
}

// tasksLocalUI is the drawing's own state, the page's and the panel's.
type tasksLocalUI struct {
	sessionMoreOpen                     bool
	renameTaskID, taskName, renamePress string
	taskNameFocused                     bool
	draft                               string
	// focusDraft: the draft takes the focus and comes into sight, once;
	// draftSel is what of it to select then (an example's words to
	// change), in runes.
	focusDraft   bool
	draftFocused bool // Only the compact panel editor owns the send shortcut.
	draftSel     *[2]int
	// query searches the tasks, and shown is how many rows show (0: the
	// first batch).
	query string
	shown int
	// Tasks started here stay visible until the next search or visit.
	sent map[string]bool
	// typed are the answers typed to a request's questions, by
	// "task/request/question", and choices the options chosen, by
	// "task/request" and question, until they are sent.
	typed   map[string]*string
	choices map[string]map[string]string
	// open are the lines that show what is under them (disclosure).
	open   map[string]bool
	undo   undoLocalUI
	copied string // the task whose answer was just copied
	// panelScroll is the panel's card's, and panelAt what it was last
	// brought to the turn of now for.
	sessions                             answerCardUI
	reveal                               string
	resizing                             bool
	panelDraftHeight, panelDraftMeasured float32
	panelScroll                          ui.ScrollState
	panelAt                              taskPanelAt
}

// Scroll again when the active task, approval or turn changes.
type taskPanelAt struct {
	task, tone, ask string
	now             float32
}

// typedFor is the text typed as the answer of key, to bind a field to.
func (l *tasksLocalUI) typedFor(key string) *string {
	if l.typed == nil {
		l.typed = map[string]*string{}
	}
	if l.typed[key] == nil {
		l.typed[key] = new(string)
	}
	return l.typed[key]
}

func tasksPage(c *ui.Context, state *tasksViewState, actions tasksActions, local *tasksLocalUI) {
	t := c.Theme()
	topBar(c, i18n.T("Vocode"), i18n.T("Speak a task, and Voxt works on it in a folder on this Mac"), func() {
		if state.Total > 0 || local.query != "" {
			if searchField(c, "tasks-search", &local.query, i18n.T("Search"), px(t, 240)).Label(i18n.T("Search tasks")).Changed() {
				local.sent = nil
				local.shown = 0
			}
		}
		ui.Box(c.Key("task-settings-wrap")).Shrink(0).Children(func() {
			button := iconButton(c.Key("tasks-settings-open"), icons.Tuning2, i18n.T("Vocode settings")).Shrink(0)
			if state.PermissionHint {
				button.Tooltip(i18n.T("Set up Mac app control"))
				size := px(t, 7)
				ui.Box(c.Key("permission-dot")).Absolute().Top(px(t, 1)).Right(px(t, 1)).Size(size, size).Radius(size / 2).Background(ui.Hex("#31BE65")).PassThrough()
			}
			if button.Clicked() {
				actions.navigate(tasksSettingsPath)
			}
		})
		if primaryButton(c.Key("task-start"), i18n.T("New task")).Disabled(state.Sending).Clicked() {
			actions.newPanelTask()
		}
	})
	if state.Ticking {
		c.After(time.Second) // the times of the tasks at work, the download's bar
	}
	pageScroll(c, "tasks-scroll").Grow(1).MinHeight(0).Children(func() {
		pageColumn(c).Gap(px(t, sp4)).Children(func() {
			keyNotice(c, state.KeyNotice, actions)
			ui.Column(c.Key("tasks-top")).Gap(px(t, sp2)).Children(func() {
				if !state.InPanel && state.NewDraft && linkButton(c.Key("review-new"), i18n.T("Review new task")).Disabled(state.Sending).Clicked() {
					actions.reviewNewTask()
				}
				if !state.InPanel && state.To == "" { // else it is in that task's card
					card(c.Key("task-composer")).Children(func() {
						taskDraftField(c, &state.taskDraftViewState, i18n.T("What should it do?"), actions, local, func() {
							if !state.NoKeys {
								caption(c, state.Hint)
							}
						})
					})
				}
				tasksSettingsLine(c, state, actions)
			})
			tasksExamples(c, state, actions)
			for i := range state.Tasks {
				if task := &state.Tasks[i]; task.Open {
					taskCard(c, state, task, actions, local)
				} else {
					taskRow(c, task, actions, local)
				}
			}
			for _, day := range state.Days {
				ui.Column(c.Key("day-" + day.Title)).Gap(px(t, sp2)).Children(func() {
					caption(c, day.Title).FontWeight(600)
					for i := range day.Tasks {
						taskRow(c, &day.Tasks[i], actions, local)
					}
				})
			}
			if state.NoMatch != "" {
				caption(c, state.NoMatch)
			}
			if state.More != "" && ghostButton(c.Key("tasks-more"), state.More).Clicked() {
				local.shown = state.Shown + tasksBatch
			}
		})
	})
}

// taskCard is a task whole, with the page's own actions at its corner.
func taskCard(c *ui.Context, state *tasksViewState, task *taskViewState, actions tasksActions, local *tasksLocalUI) {
	t := c.Theme()
	row := card(c.Key("task-" + task.ID))
	local.revealTask(row, task.ID)
	row.Children(func() {
		ui.Row(c.Key("head")).Gap(px(t, sp2)).AlignItems(ui.Start).Children(func() {
			ui.Column(c).Gap(px(t, 4)).Grow(1).MinWidth(0).Children(func() { taskCardHead(c, task) })
			if iconButton(c.Key("folder"), icons.FolderOpen, i18n.Platform("Show the folder in Finder", "Show the folder in File Explorer")).Clicked() {
				actions.showTaskFolder(task.ID)
			}
			if len(task.Asks) == 0 && !state.Sending && iconButton(c.Key("fold"), icons.AltArrowUp, i18n.T("Show less")).Clicked() {
				actions.collapseTaskDraft()
			}
		})
		taskTurns(c, task, actions)
		for _, said := range task.Words {
			panelRequest(c, said, tok(t))
		}
		taskCardBody(c, task, actions, local, false, 0, nil)
		taskCardFoot(c, task, &state.taskDraftViewState, actions, local, false)
	})
}

func (l *tasksLocalUI) revealTask(row ui.Element, id string) {
	if l.reveal == id {
		row.ScrollIntoView()
		l.reveal = ""
	}
}

// A row opens the conversation in the floating panel.
func taskRow(c *ui.Context, task *taskViewState, actions tasksActions, local *tasksLocalUI) {
	t := c.Theme()
	k := tok(t)
	ui.Row(c.Key("entry-" + task.ID)).AlignItems(ui.Center).Gap(4).Children(func() {
		row := ghostBase(c.Key("row-"+task.ID)).Padding(px(t, 6), px(t, sp2)).Label(task.displayTitle()).Grow(1).MinWidth(0)
		local.revealTask(row, task.ID)
		row.Children(func() {
			ui.Row(c).Gap(px(t, sp2)).AlignItems(ui.Center).Grow(1).MinWidth(0).Children(func() {
				if task.Tone != toneWait {
					statusDot(c, toneColor(k, task.Tone))
				}
				if task.HasDraft {
					caption(c, i18n.T("Draft")).TextColor(k.AccentInk).Shrink(0)
				}
				ui.Text(c, task.displayTitle()).FontWeight(600).SingleLine().Ellipsis("…").MinWidth(0).Shrink(1)
				line := task.Line
				if task.Running {
					line = i18n.T("%s, %s", task.Status, task.Time)
				}
				ui.Text(c, line).TextColor(k.Text2).SingleLine().Ellipsis("…").Grow(1).MinWidth(0).Basis(0)
				caption(c, task.Clock).SingleLine().Shrink(0)
			})
		})
		if row.Clicked() {
			actions.panelShowTask(task.ID)
		}
		if iconButton(c.Key("folder"), icons.FolderOpen, i18n.Platform("Show the folder in Finder", "Show the folder in File Explorer")).Clicked() {
			actions.showTaskFolder(task.ID)
		}
		if fix := task.Problem; fix != nil && fix.Action != "" && fix.Button != "" && !task.HasDraft {
			if ui.Button(c.Key("fix"), fix.Button).Clicked() {
				actions.fixTask(task.ID, fix.Action)
			}
		} else if task.CanContinue && !task.HasDraft && ui.Button(c.Key("continue"), i18n.T("Resume task")).Clicked() {
			actions.continueTask(task.ID)
		}
		if task.Running {
			if task.Tone != toneStop && ui.Button(c.Key("stop"), i18n.T("Stop")).Clicked() {
				actions.stopTask(task.ID)
			}
		} else if !task.HasDraft && iconButton(c.Key("remove"), icons.TrashBinMinimalistic, i18n.T("Delete the task (its files stay)")).Clicked() {
			actions.removeTask(task.ID)
		}
	})
	taskServicesBlock(c.Key("services-"+task.ID), task, actions)
}

func taskModelPicker(c *ui.Context, choice string, models []settingsLanguageViewState, actions tasksActions) {
	if ui.Select(c.Key("task-model"), &choice, settingsLanguageLabels(models)).Label(i18n.T("Choose task model")).Width(px(c.Theme(), 290)).Changed() {
		actions.chooseTaskModel(settingsLanguageCode(choice, models))
	}
}

// Show the task settings below the draft, leaving the shortcut in the composer.
func tasksSettingsLine(c *ui.Context, state *tasksViewState, actions tasksActions) {
	if len(state.Models) > 0 {
		ui.Row(c.Key("tasks-model-line")).Gap(px(c.Theme(), 6)).AlignItems(ui.Center).Wrap().Children(func() {
			taskModelPicker(c, state.ModelLabel, state.Models, actions)
			caption(c, state.ModelHint).MinWidth(0)
		})
	}
	caption(c, state.Settings).MinWidth(0)
	for _, problem := range state.KeyProblems {
		warnLine(c, problem)
	}
}

// tasksExamples are tasks to try on a page without any: a click puts one
// in the draft, which the user sends or changes.
func tasksExamples(c *ui.Context, state *tasksViewState, actions tasksActions) {
	if len(state.Examples) == 0 {
		return
	}
	t := c.Theme()
	ui.Column(c.Key("tasks-examples")).Gap(px(t, sp2)).Children(func() {
		ui.Text(c, i18n.T("Try one")).FontWeight(600)
		ui.Column(c).Gap(px(t, 2)).AlignItems(ui.Start).Children(func() {
			for _, example := range state.Examples {
				b := ghostBase(c.Key(example)).Label(example).MaxWidthPercent(100).Padding(px(t, 6), px(t, 8)).Gap(px(t, sp2)).AlignItems(ui.Center)
				b.Children(func() {
					ui.Icon(c, icons.ArrowToDownLeft.Linear).Size(px(t, 14), px(t, 14)).TextColor(tok(t).Text2).Shrink(0)
					ui.Text(c, example).MinWidth(0).Shrink(1)
				})
				if b.Clicked() {
					actions.chooseTaskExample(example)
				}
			}
		})
	})
}

// taskFixLine is a problem, or a step still to take, in one sentence with
// the button that solves it; a bar while it is being solved.
func taskFixLine(c *ui.Context, key, task string, fix *taskFixViewState, actions tasksActions) {
	if fix == nil {
		return
	}
	t := c.Theme()
	k := tok(t)
	ic, col := icons.InfoCircle, k.Text2
	if fix.Warn {
		ic, col = icons.DangerTriangle, k.Warning
	}
	trailing := func() {
		if len(fix.Models) > 0 {
			taskModelPicker(c, fix.Button, fix.Models, actions)
			return
		}
		if fix.Detail != "" {
			infoTip(c.Key("detail"), fix.Detail)
		}
		button := ui.Button
		if task != "" && fix.Action != taskFixContinue {
			button = primaryButton // until it is solved, to continue fails again
		}
		if fix.Button != "" && fix.Action != "" && button(c.Key("fix"), fix.Button).Clicked() {
			actions.fixTask(task, fix.Action)
		}
	}
	ui.Column(c.Key(key)).Gap(px(t, 4)).Children(func() {
		if fix.Action == taskFixTold {
			taskPermissionNotice(c, fix, trailing)
			return
		}
		banner(c, ic, col, fix.Text, trailing).Shrink(0)
		if fix.Progress >= 0 {
			ui.Progress(c, float64(fix.Progress)).Label(fix.Text)
		}
	})
}

// Keep the destination visible above the permissions, even with a long URL.
func taskPermissionNotice(c *ui.Context, fix *taskFixViewState, trailing func()) {
	t := c.Theme()
	ui.Row(c).Gap(px(t, sp2)).AlignItems(ui.Center).Padding(px(t, sp2), px(t, sp3)).
		Radius(px(t, radiusControl)).Background(tok(t).Subtle).Wrap().Children(func() {
		ui.Column(c).Gap(px(t, 4)).Grow(1).Basis(px(t, 240)).MinWidth(0).Children(func() {
			ui.Row(c).Gap(px(t, sp2)).AlignItems(ui.Center).Wrap().Children(func() {
				ui.Text(c, fix.Model).FontWeight(600).MinWidth(0)
				if fix.Address != "" {
					caption(c, fix.Address).MinWidth(0)
				}
			})
			ui.Text(c, fix.Text).FontSize(px(t, fsCaption))
		})
		trailing()
	})
}

// linkButton is an action that reads as a link in a line of text.
func linkButton(c *ui.Context, label string) ui.Element {
	t := c.Theme()
	k := tok(t)
	b := ghostBase(c).Padding(px(t, 1), px(t, 4))
	b.Children(func() { ui.Text(c, label).FontSize(px(t, fsCaption)).TextColor(k.AccentInk).SingleLine() })
	return b
}
