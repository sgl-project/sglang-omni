package main

// The task panel's drawing (tasks_panel.go has its states): the capsule,
// or a card with the draft or one task (tasks_card_view.go), under a head
// with Open in Voxt and Close, and the tabs of several tasks.

import (
	"strconv"
	"strings"
	"time"

	"github.com/egoist/mygo"
	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/icons"
	"github.com/sgl-project/sglang-omni/Voxt/internal/overlay/layout"
)

type taskPanelActions interface {
	sessionRowActions
	tasksActions // the page's: both show the same cards
	panelFold()
	reopenTaskPanel()
	toggleTaskPanelAfterFrame()
	closeTaskTab(id string)
	dismissTaskCapsule()
	nameTask(id, name string)
	newPanelTask()
	dragTaskPanel(dx, dy float32)
	endTaskPanelDrag() bool
	panelOpenMain()
	panelHovered(on bool)
	measureTaskCapsule(w, h float32)
	resizeTaskCard(edges uint8, dx, dy float32)
	endTaskResize()
}

// taskPanelLook is how the panel draws: Voxt's palette, the face's
// radius and alpha, motion.
type taskPanelLook struct {
	Palette string
	Dark    bool // the dark face, or the light one
	Radius  float32
	Alpha   float32
	Motion  bool
}

func taskPanelContent(state func() (taskPanelViewState, bool), actions taskPanelActions, local *tasksLocalUI, look func() taskPanelLook) mygo.Content {
	return hudContent(func(c *ui.Context) {
		if s, active := state(); active {
			taskPanelView(c, &s, actions, local, look())
		}
	})
}

func taskPanelView(c *ui.Context, state *taskPanelViewState, actions taskPanelActions, local *tasksLocalUI, look taskPanelLook) {
	c.SetTheme(overlayTheme(look.Palette, look.Dark))
	defer c.Root().Background(ui.Transparent)
	if !look.Motion {
		c.DisableAnimations()
	}
	if !state.Open || state.Card == nil || local.renameTaskID != state.Card.ID {
		local.renameTaskID = ""
	}
	if state.Ticking {
		c.After(time.Second) // the times
	}
	k := tok(c.Theme())
	// note (Xinhao Tan): as wide as the widest face, not the window, or a capsule measures no wider than the window it is drawn in.
	ui.Column(c).Width(float32(max(panelCardW, state.Width)) + 2*layout.Pad).FillHeight().Padding(layout.Pad).AlignItems(ui.Start).Children(func() {
		// MyGo sends each press to the innermost interactive element. Tabs
		// share the background drag, while editors and selectable text keep theirs.
		held := false
		handle := func(e ui.Element) bool {
			if dx, dy, down := e.Dragged(); down {
				held = true
				actions.dragTaskPanel(dx, dy)
			}
			return e.Clicked() && !actions.endTaskPanelDrag()
		}
		var face ui.Element
		if !state.Open {
			// The tab strip is gone. Reveal the current tab once when it returns.
			local.sessions.sessionShown = 0
			face = panelCapsule(c, &state.Capsule, k, look, func() {
				if state.Ticking || state.Draft.Sending {
					return
				}
				closeButton := ui.ButtonBase(c.Key("dismiss-capsule")).Margin(0, -3, 0, 3).Size(22, 22).Shrink(0).Radius(11).Center().Label(i18n.T("Close")).Tooltip(i18n.T("Close"))
				if closeButton.Hovered() {
					closeButton.Background(ovInk(c, 0.10))
				}
				closeButton.Children(func() { ui.Icon(c, icons.Close.Linear).Size(13, 13).TextColor(tok(c.Theme()).Text2) })
				if handle(closeButton) {
					actions.dismissTaskCapsule()
				}
			})
			if handle(face) {
				actions.toggleTaskPanelAfterFrame()
			}
		} else {
			face = overlaySurface(ui.Column(c.Key("panel-face")).Shrink(0), k, look.Radius, look.Alpha).Size(float32(state.Width), float32(state.Height)).
				Padding(0, 18, 14, 18).Gap(10)
			face.Children(func() {
				panelCard(c, state, actions, local, k, handle)
				cardResizeEdges(c, cardEdgesAll, actions.resizeTaskCard, actions.endTaskResize, &local.resizing)
			})
		}
		if state.Open {
			handle(face)
		}
		if !held {
			local.renamePress = ""
			actions.endTaskPanelDrag()
		}
		actions.panelHovered(face.Hovered())
		if b := face.Bounds(); !state.Open && b.W > 0 {
			actions.measureTaskCapsule(b.W, b.H)
		}
	})
}

// taskPanelAt is what brings the panel to the turn of now: another task,
// another state of it, or another place (now) where that turn begins.
type taskPanelAt struct {
	task, tone string
	now        float32
}

// panelCard is the open panel: its head, the tabs, and the draft of a new
// task or a task's card, whose middle scrolls when it is long.
func panelCard(c *ui.Context, state *taskPanelViewState, actions taskPanelActions, local *tasksLocalUI, k *tokens, handle func(ui.Element) bool) {
	recording := state.Draft.Voice != nil && (state.Draft.Voice.Recording || state.Draft.Recognizing)
	editing := local.renameTaskID != ""
	ui.Row(c.Key("head")).Height(48).Margin(0, -6, 0, 0).Gap(8).AlignItems(ui.Center).Shrink(0).Children(func() {
		ui.Icon(c, tasksIcon.Linear).Size(24, 24).TextColor(ovInk(c, 0.88)).Label(i18n.T("Task")).Shrink(0)
		if len(state.Sessions) != 0 {
			cardTitle(c, "Voxt").SingleLine().Shrink(0)
		}
		panelTabs(c, state, actions, local, k, recording, handle)
		if cardIconButton(c.Key("open-main"), i18n.T("Open in Voxt"), i18n.T("Open in Voxt"), icons.SquareArrowRightUp, !recording) {
			actions.panelOpenMain()
		}
		if cardIconButton(c.Key("close"), i18n.T("Close"), "", icons.Close, true) {
			actions.toggleTaskPanelAfterFrame()
		}
	})
	ui.Box(c).Height(1).Margin(-10, -18, 2, -18).Background(ovCardRule(c)).Shrink(0)
	task := state.Card
	// On a request for a permission Esc is its "Don't allow".
	asks := task != nil && !state.Drafting && len(task.Asks) > 0 && len(task.Asks[0].Questions) == 0
	if !editing && state.Focused && !recording && !state.Draft.Sending && c.Shortcut(ui.Cmd, ui.KeyW) {
		if task == nil {
			actions.closeTaskTab("")
		} else if !task.Running {
			actions.closeTaskTab(task.ID)
		}
	}
	if !editing && state.Focused && !asks && c.Shortcut(0, ui.KeyEscape) {
		actions.toggleTaskPanelAfterFrame()
	}
	if task == nil {
		draft := state.Draft
		ui.Row(c.Key("new-task-context")).Gap(5).AlignItems(ui.Center).Shrink(0).Children(func() {
			ui.Icon(c, icons.FolderOpen.Linear).Size(14, 14).TextColor(tok(c.Theme()).Text2).Shrink(0)
			truncText(c, draft.Folder).FontSize(12).TextColor(tok(c.Theme()).Text2).Selectable()
			infoTip(c.Key("info"), i18n.T("macOS may show Voxt’s name when it blocks a task from reading another app’s data.")).Shrink(0)
		})
		draft.Folder = ""
		taskDraftField(c, &draft, i18n.T("What should it do?"), actions, local, func() {
			taskFollowUpControls(c, &draft, actions, local.draft)
		})
		return
	}
	taskCardStatus(c, task)
	inline := state.Draft.To == task.ID && len(task.Asks) == 0
	var tools func()
	if inline && task.Give != "" {
		tools = func() {
			if task.CanInsert && cardIconButton(c.Key("insert"), i18n.T("Insert"), i18n.T("Insert"), icons.LineInsert, true) {
				actions.insertTaskAnswer(task.ID)
			}
			if task.Result != nil && task.Result.Mail != nil {
				return // The draft already has a copy button for each field.
			}
			label, icon := i18n.T("Copy"), icons.Copy
			if local.copied == task.ID {
				label, icon = i18n.T("Copied"), icons.CopyCheck
			}
			if cardIconButton(c.Key("copy"), label, label, icon, true) {
				actions.copyTaskAnswer(task.ID)
			}
		}
	}
	// Keep the scroll thumb in the card inset, clear of Copy and Insert.
	body := ui.Scroll(c.Key("panel-body")).Grow(1).Shrink(1).MinHeight(0).
		Margin(0, -12, 0, 0).Padding(0, 12, 0, 0).TrackScroll(&local.panelScroll)
	body.Children(func() {
		content := ui.Column(c.Key("panel-content")).Gap(taskCardGap)
		content.Children(func() {
			// The turn of now is in sight as it begins, asks and ends, for
			// Insert to take what the user sees; from there they scroll.
			uiTitle := panelRequest(c, task.Title, k)
			now := taskTurns(c, task, actions)
			if len(task.Turns) > 0 {
				now += uiTitle.Bounds().H + taskCardGap
			}
			at := taskPanelAt{task.ID, task.Tone, now}
			if at != local.panelAt {
				local.panelAt, local.panelScroll.Y = at, at.now
				c.Invalidate()
			}
			for _, said := range task.Words {
				panelRequest(c, said, k)
			}
			taskCardBody(c, task, actions, local, !editing && state.Focused && !state.Drafting, state.Question, tools)
		})
	})
	if inline {
		taskServicesBlock(c, task, actions)
		panelDraftDivider(c, local, body.Bounds().H)
		taskDraftField(c, &state.Draft, i18n.T("Say or type it"), actions, local, func() {
			taskFollowUpControls(c, &state.Draft, actions, local.draft)
			d := &state.Draft
			if task.CanContinue && task.Tone == toneStop && !task.HasDraft && !d.Sending && !d.Recognizing &&
				(d.Voice == nil || !d.Voice.Recording) && local.draft == "" && ui.Button(c.Key("resume"), i18n.T("Resume task")).Clicked() {
				actions.continueTask(task.ID)
			}
		})
		return
	}
	taskCardFoot(c, task, &state.Draft, actions, local, !editing && state.Focused && !state.Drafting)
}

// taskDraftField is the one draft, wherever it shows: the words, what
// keeps them from going, what goes along, and Send. Enter sends, Shift
// Enter breaks the line. left is what stands beside Send.
func taskDraftField(c *ui.Context, draft *taskDraftViewState, placeholder string, actions tasksActions, local *tasksLocalUI, left func()) {
	t := c.Theme()
	k := tok(t)
	if draft.Folder != "" {
		ui.Text(c.Key("folder"), draft.Folder).FontSize(12).TextColor(k.Text2).SingleLine().Ellipsis("…").Tooltip(draft.Folder).Selectable()
	}
	for i := range draft.Blocks {
		taskFixLine(c, "block-"+draft.Blocks[i].Action, "", &draft.Blocks[i], actions)
	}
	if draft.LiveText != "" {
		if local.draft == "" {
			placeholder = draft.LiveText
		} else {
			cardNote(c, draft.LiveText).SingleLine().Ellipsis("…")
		}
	}
	ready := draft.Ready && strings.TrimSpace(local.draft) != ""
	var field ui.Element
	if draft.Voice != nil {
		field = ui.TextAreaBase(c.Key("draft"), &local.draft).FontSize(17).TextColor(ovCardText(c)).Lines(2, 3)
		if draft.To == "" {
			field.Grow(1).MinHeight(0)
		} else {
			local.panelDraftMeasured = field.Bounds().H
			if local.panelDraftHeight > 0 {
				field.Height(local.panelDraftHeight).MinHeight(26).Shrink(0)
			}
		}
	} else {
		field = ui.TextArea(c.Key("draft"), &local.draft).Lines(2, 8)
	}
	field.Label(i18n.T("Task")).Placeholder(placeholder).Disabled(draft.Sending)
	field.OnChange(func() { actions.editTaskDraft(draft.To) })
	field.OnTextKey(func(key ui.TextKey) bool {
		if key.Key != ui.KeyEnter || key.Mods != 0 && key.Mods != ui.Cmd {
			return false
		}
		if draft.ReturnFinishes && key.Mods == 0 {
			actions.taskMicrophone()
		} else if ready {
			actions.sendTask()
		}
		return true
	})
	revealSend := local.focusDraft && draft.Voice == nil && draft.To != ""
	if local.focusDraft {
		local.focusDraft = false
		field.Focus()
		if !revealSend {
			field.ScrollIntoView()
		}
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
	foot := ui.Row(c.Key("draft-foot")).Gap(px(t, sp2)).AlignItems(ui.Center).Shrink(0)
	if revealSend {
		// A restored conversation can push Send below the visible draft.
		foot.ScrollIntoView()
	}
	foot.Children(func() {
		left()
		if draft.Recognizing || draft.Voice != nil && draft.Voice.Recording {
			return // Review the transcript before sending it.
		}
		ui.Spacer(c)
		stop := draft.CanStop && c.Shortcut(ui.Cmd, ui.KeyPeriod)
		if draft.CanStop && strings.TrimSpace(local.draft) == "" {
			stop = taskStopButton(c.Key("stop")) || stop
		} else if taskSendButton(c, draft, ready) && !stop {
			actions.sendTask()
		}
		if stop {
			actions.stopTask(draft.To)
		}
	})
	// The buttons work on the draft too: a press on Send must not release the task.
	focused, was := field.Focused() || foot.FocusWithin(), ui.Local(field, "focused", func() bool { return false })
	if *was && !focused && !draft.Sending {
		actions.leaveTaskDraft()
	}
	*was = focused
}

func taskStopButton(c *ui.Context) bool {
	button := ui.ButtonBase(c).Size(layout.CardBtn, layout.CardBtn).Radius(layout.CardBtn / 2).Center().Shrink(0).
		Label(i18n.T("Stop"))
	tooltip(c, button, withKeys(i18n.T("Stop task"), commandKey(".")))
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
		return cardPrimary(c.Key("send"), i18n.T("Send"), ready)
	}
	return primaryButton(c.Key("send"), i18n.T("Send")).Disabled(!ready).Clicked()
}

// Stop only ends recording. The user reviews the draft before sending.
func taskFollowUpControls(c *ui.Context, draft *taskDraftViewState, actions tasksActions, text string) {
	if voice := draft.Voice; voice != nil {
		if draft.Recognizing {
			cardNote(c, i18n.T("Transcribing…"))
		} else if voice.Recording {
			label := i18n.T("Stop recording")
			tip := label
			if draft.ReturnFinishes {
				tip = withKeys(tip, "↵")
			}
			stop := tooltip(c, ui.ButtonBase(c.Key("stop-recording")).Size(layout.CardBtn, layout.CardBtn).Center().Shrink(0).Label(label), tip)
			if stop.Children(func() {
				ui.Icon(c, icons.Stop.Bold).Size(layout.CardBtnIcon, layout.CardBtnIcon).TextColor(c.Theme().Accent)
			}).Clicked() {
				actions.taskMicrophone()
			}
			if draft.Elapsed != "" {
				statusDot(c, c.Theme().Accent)
				ui.Text(c, draft.Elapsed).FontSize(13).FontFeatures("tnum").TextColor(c.Theme().Accent).Shrink(0)
			}
			cardWave(c, voice.Levels[:], voice.Wave, true, voice.Heard, voice.Motion, voice.Phase)
		} else if cardMicrophone(c, voice, i18n.T("Record"), i18n.T("Stop recording")) {
			actions.taskMicrophone()
		}
		if draft.Recognizing || voice.Recording {
			ui.Spacer(c)
			if linkButton(c.Key("cancel-voice"), i18n.T("Cancel")).Clicked() {
				actions.cancelSession()
			}
			return
		}
	}
	if draft.To == "" {
		return
	}
	label := i18n.T("Make it a new task")
	if strings.TrimSpace(text) == "" {
		if draft.Voice != nil {
			return
		}
		label = i18n.T("Cancel")
	}
	if linkButton(c.Key("new-task"), label).Clicked() {
		actions.talkToTask("")
	}
}

func panelRequest(c *ui.Context, text string, k *tokens) ui.Element {
	return ui.Box(c).AlignSelf(ui.End).MaxWidthPercent(94).Padding(7, 12).Radius(12).Background(k.AccentSoft).Children(func() {
		ui.Text(c, text).FontSize(15).TextColor(k.Text).Selectable()
	})
}

// The same session order and shortcuts as Rewrite, in the panel's title bar.
func panelTabs(c *ui.Context, state *taskPanelViewState, actions taskPanelActions, local *tasksLocalUI, k *tokens, locked bool, handle func(ui.Element) bool) {
	ui.ScrollHorizontal(c.Key("tabs")).Height(48).Shrink(1).MinWidth(0).Label(i18n.T("Sessions")).Children(func() {
		ui.Row(c).Gap(8).AlignItems(ui.Center).Children(func() {
			// Without sessions, Tabs is populated only for multiple tasks
			// or a task alongside a new draft.
			multiple := len(state.Sessions) > 1 || len(state.Sessions) == 0 && len(state.Tabs) > 0
			number := 0
			tab := func(id int, title, tip, label string, current bool, tone, taskID string) bool {
				number++
				if taskID != "" && taskID == local.renameTaskID {
					field := ui.TextInputBase(c.Key("rename-"+taskID), &local.taskName).
						Label(i18n.T("Task title")).Placeholder(title).Width(sessionChipNameW).Height(30).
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
			for i, chip := range state.Sessions {
				title := chip.Title
				if title == "" {
					title = i18n.T("New session")
				}
				tip := chip.Full
				if tip == "" {
					tip = title
				}
				if tab(chip.ID, title, tip, i18n.T("Session %d", i+1), chip.Current, chip.Tone, chip.TaskID) {
					if chip.Task {
						actions.switchTaskSession(chip.TaskID)
					} else {
						actions.switchSession(chip.ID)
					}
				}
			}
			if len(state.Sessions) == 0 {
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
			}
		})
	})
	if state.Card != nil {
		if cardIconButton(c.Key("new"), i18n.T("New task"), i18n.T("New task"), icons.Add, !locked && !state.Draft.Sending) {
			actions.newPanelTask()
		}
	} else if len(state.Sessions) > 0 && cardIconButton(c.Key("new-session"), i18n.T("New session"), i18n.T("New session"), icons.Add, !locked && !state.Draft.Sending) {
		actions.newSession()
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

// Keep the rule thin and let the surrounding gap take the drag.
func panelDraftDivider(c *ui.Context, local *tasksLocalUI, replyHeight float32) {
	edge := ui.Box(c.Key("draft-divider")).Height(13).Margin(-6, 0, -6, 0).Shrink(0).Center().
		Cursor(ui.CursorResizeNS).Role(ui.RoleSplitter).Label(i18n.T("Resize follow-up input"))
	_, dy, held := edge.Dragged()
	ink := ovCardRule(c)
	if held || edge.Hovered() {
		ink = c.Theme().Accent
	}
	edge.Children(func() { ui.Box(c).Height(1).FillWidth().Background(ink) })
	h := local.panelDraftHeight
	if h == 0 {
		h = local.panelDraftMeasured
	}
	if h <= 0 {
		return
	}
	// Leave part of the reply visible even after the window shrinks.
	limit := max(float32(26), h+replyHeight-72)
	next := local.panelDraftHeight
	if held && dy != 0 {
		next = max(float32(26), h-dy)
	}
	if edge.DoubleClicked() {
		next = 0
	}
	next = min(next, limit)
	if next != local.panelDraftHeight {
		local.panelDraftHeight = next
		c.Invalidate()
	}
}
