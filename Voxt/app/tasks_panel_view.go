package main

// The task panel's drawing (tasks_panel.go has its states): the capsule,
// or a card with the draft or one task (tasks_card_view.go), under a head
// with Open in Voxt and Close, and the tabs of several tasks.

import (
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
	CardTint string
	Palette  string
	Dark     bool // the dark face, or the light one
	Black    bool // settings.Appearance.Theme == black
	Radius   float32
	Alpha    float32
	Motion   bool
	scale    float64
}

func taskPanelContent(state func() (taskPanelViewState, bool), actions taskPanelActions, local *tasksLocalUI, look func() taskPanelLook) mygo.Content {
	return hudContent(func(c *ui.Context) {
		if s, active := state(); active {
			look := look()
			scaledCardView(look.scale, func(c *ui.Context) {
				taskPanelView(c, &s, actions, local, look)
			})(c)
		}
	})
}

func taskPanelView(c *ui.Context, state *taskPanelViewState, actions taskPanelActions, local *tasksLocalUI, look taskPanelLook) {
	local.draftFocused = false
	c.SetTheme(sessionCardTheme(look.Palette, look.CardTint, look.Dark, look.Black, true))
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
			face = voiceFace(c, ui.Column(c.Key("panel-face")).Shrink(0), look.Radius, look.Alpha).Size(float32(state.Width), float32(state.Height)).
				Padding(0, 18, 14, 18).Gap(10)
			if state.Quick {
				face.Padding(10, 14, 10, 14).Gap(6)
			} else if len(state.Sessions) > 0 {
				face.Padding(layout.CardPadTop-layout.Border, layout.CardPadX-layout.Border, layout.CardPadY-layout.Border).Gap(8)
			}
			face.Children(func() {
				if state.Quick {
					quickTaskView(c, state, actions, local)
					return
				}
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
		// The native window is scaled for drawing; the measured base size is not.
		if b := face.LayoutBounds(); !state.Open && b.W > 0 {
			actions.measureTaskCapsule(b.W, b.H)
		}
	})
}

// panelCard is the open panel: its head, the tabs, and the draft of a new
// task or a task's card, whose middle scrolls when it is long.
func panelCard(c *ui.Context, state *taskPanelViewState, actions taskPanelActions, local *tasksLocalUI, k *tokens, handle func(ui.Element) bool) {
	recording := state.Draft.Voice != nil && (state.Draft.Voice.Recording || state.Draft.Recognizing)
	editing := local.renameTaskID != ""
	choosing := local.sessions.sessionAddOpen || local.sessionMoreOpen
	if len(state.Sessions) > 0 {
		ui.Row(c.Key("head")).Height(layout.CardHeadH).Shrink(0).Gap(layout.CardHeadGap).AlignItems(ui.Center).Children(func() {
			voiceModeTile(c, tasksIcon, i18n.T("Task"))
			cardTitle(c, "Voxt").SingleLine()
			ui.Box(c).Grow(1).MinWidth(0)
			more := boxMenuButton(c, "task-more", i18n.T("More"), icons.MenuDots)
			if recording {
				local.sessionMoreOpen = false
			} else if more.Clicked() {
				local.sessionMoreOpen = !local.sessionMoreOpen
			}
			ui.Popover(c, more, &local.sessionMoreOpen, func() {
				ui.Column(c).MinWidth(180).Children(func() {
					if menuRow(c.Key("open-main"), i18n.T("Open in Voxt"), "", false, false) {
						local.sessionMoreOpen = false
						actions.panelOpenMain()
					}
					if canClearSessions(state.Sessions) && menuRow(c.Key("clear-sessions"), i18n.T("Clear all sessions…"), "", false, true) {
						local.sessionMoreOpen = false
						actions.askClearSessions()
					}
				})
			})
			if voiceIconButton(c.Key("close"), i18n.T("Close"), withKeys(i18n.T("Close"), "Esc"), icons.Close, true) {
				actions.toggleTaskPanelAfterFrame()
			}
		})
		sessionRow(c, state.Sessions, 0, actions, &local.sessions, &taskStrip{actions, local, handle, recording, state.Draft.Sending})
	} else {
		ui.Row(c.Key("head")).Height(48).Margin(0, -6, 0, 0).Gap(8).AlignItems(ui.Center).Shrink(0).Children(func() {
			ui.Icon(c, tasksIcon.Linear).Size(24, 24).TextColor(ovInk(c, 0.88)).Label(i18n.T("Task")).Shrink(0)
			panelTabs(c, state, actions, local, k, recording, handle)
			if cardIconButton(c.Key("open-main"), i18n.T("Open in Voxt"), i18n.T("Open in Voxt"), icons.SquareArrowRightUp, !recording) {
				actions.panelOpenMain()
			}
			if cardIconButton(c.Key("close"), i18n.T("Close"), "", icons.Close, true) {
				actions.toggleTaskPanelAfterFrame()
			}
		})
		ui.Box(c).Height(1).Margin(-10, -18, 2, -18).Background(ovCardRule(c)).Shrink(0)

	}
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
	if !choosing && !editing && state.Focused && !asks && c.Shortcut(0, ui.KeyEscape) {
		actions.toggleTaskPanelAfterFrame()
	}
	if task == nil {
		draft := state.Draft
		ui.Row(c.Key("new-task-context")).Gap(5).AlignItems(ui.Center).Shrink(0).Children(func() {
			if draft.Inputs.Enabled {
				if iconButton(c.Key("pick-folder"), icons.FolderOpen, i18n.T("Choose a folder…")).Disabled(draft.Sending || draft.Inputs.Blocked).Clicked() {
					actions.pickDraftFolder()
				}
			} else {
				ui.Icon(c, icons.FolderOpen.Linear).Size(14, 14).TextColor(tok(c.Theme()).Text2).Shrink(0)
			}
			truncText(c, draft.Folder).FontSize(12).TextColor(tok(c.Theme()).Text2).Selectable().Tooltip(draft.Folder)
			if draft.Inputs.Folder != "" {
				taskGrantStatus(c, draft.Inputs.Folder, actions, draft.Sending)
				return
			}
			infoTip(c.Key("info"), i18n.T("macOS may show Voxt’s name when it blocks a task from reading another app’s data.")).Shrink(0)
		})
		draft.Folder, draft.Inputs.Folder = "", ""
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
			if task.CanInsert && cardIconButton(c.Key("insert"), i18n.T("Insert"), i18n.T("Insert"), icons.Import, true) {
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
			request := panelRequest(c, task.Title, k).Bounds().H + taskCardGap
			now := taskTurns(c, task, actions)
			if len(task.Turns) > 0 {
				now += request
				request = 0
			}
			for _, said := range task.Words {
				request += panelRequest(c, said, k).Bounds().H + taskCardGap
			}
			// Keep short instructions in context. Scroll past long ones so
			// approval details and the answer remain above the fixed footer.
			at := taskPanelAt{task: task.ID, tone: task.Tone, now: now}
			if len(task.Asks) > 0 {
				at.ask = task.Asks[0].ID
			}
			if request > body.Bounds().H/2 {
				at.now += request
			}
			if at != local.panelAt {
				local.panelAt, local.panelScroll.Y = at, at.now
				c.Invalidate()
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
				(d.Voice == nil || !d.Voice.Recording) && local.draft == "" && cardPrimary(c.Key("resume"), i18n.T("Resume task"), true) {
				actions.continueTask(task.ID)
			}
		})
		return
	}
	taskCardFoot(c, task, &state.Draft, actions, local, !editing && state.Focused && !state.Drafting)
}

// taskDraftField is the one draft, wherever it shows: the words, what
// keeps them from going, what goes along, and Send. Enter sends, Shift
// Enter breaks the line. left is what stands beside Send. The return
// value reports editor focus in this window, excluding the buttons.
func taskDraftField(c *ui.Context, draft *taskDraftViewState, placeholder string, actions tasksActions, local *tasksLocalUI, left func()) bool {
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
		field = ui.TextAreaBase(c.Key("draft"), &local.draft).FontSize(layout.CardTextSize).TextColor(ovCardText(c)).Lines(2, 3)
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
	recording := draft.Voice != nil && draft.Voice.Recording
	enterSends, busy := !recording || draft.ReturnFinishes, draft.Recognizing || recording
	send := func() {
		if busy { // the recording ends and what was said is sent
			actions.sendTaskWhenHeard()
		} else if ready {
			actions.sendTask()
		}
	}
	field.OnTextKey(func(key ui.TextKey) bool {
		if !returnKeySends(key, enterSends) {
			return false
		}
		send()
		return true
	})
	// As on the Rewrite card, with the keyboard on the card but out of a field.
	if (ready || busy) && !field.Focused() && returnPressed(c, enterSends) {
		send()
	}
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
	taskInputsRow(c, draft.Inputs, actions, draft.Sending)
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
	return field.Focused()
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
	return cardPrimary(c.Key("send"), i18n.T("Send"), ready)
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
				ui.Text(c, draft.Elapsed).FontSize(13).FontFeatures("tnum").TextColor(tok(c.Theme()).AccentInk).Shrink(0)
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
		ui.Text(c, text).FontSize(layout.BubbleTextSize).FontWeight(500).TextColor(k.Text).Selectable()
	})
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
