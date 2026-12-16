package main

// The task panel's drawing (tasks_panel.go has its states): the capsule,
// or a card with the draft or one task (tasks_card_view.go), under a head
// with Open in Voxt and Close, and the tabs of several tasks.

import (
	"math"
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
	newPanelTask()
	reopenTaskPanel()
	panelOpenMain()
	panelShowTask(id string)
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

func taskPanelContent(state func() taskPanelViewState, actions taskPanelActions, local *tasksLocalUI, look func() taskPanelLook) mygo.Content {
	return hudContent(func(c *ui.Context) {
		s := state()
		taskPanelView(c, &s, actions, local, look())
	})
}

func taskPanelView(c *ui.Context, state *taskPanelViewState, actions taskPanelActions, local *tasksLocalUI, look taskPanelLook) {
	c.SetTheme(overlayTheme(look.Palette, look.Dark))
	defer c.Root().Background(ui.Transparent)
	if !look.Motion {
		c.DisableAnimations()
	}
	if state.Ticking {
		c.After(time.Second) // the times
	}
	k := tok(c.Theme())
	// note (Xinhao Tan): as wide as the widest face, not the window, or a capsule measures no wider than the window it is drawn in.
	ui.Column(c).Width(float32(max(panelCardW, state.Width)) + 2*layout.Pad).FillHeight().Padding(layout.Pad).AlignItems(ui.Start).Children(func() {
		var face ui.Element
		if !state.Open {
			face = panelCapsule(c, &state.Capsule, k, look)
			if face.Clicked() {
				actions.reopenTaskPanel()
			}
		} else {
			face = overlaySurface(ui.Column(c.Key("panel-face")).Shrink(0), k, look.Radius, look.Alpha).Size(float32(state.Width), float32(state.Height)).
				Padding(12, 14, 14, 14).Gap(10)
			face.Children(func() {
				panelCard(c, state, actions, local, k)
				cardResizeEdges(c, actions.resizeTaskCard, actions.endTaskResize, &local.resizing)
			})
		}
		actions.panelHovered(face.Hovered())
		if b := face.Bounds(); !state.Open && b.W > 0 {
			actions.measureTaskCapsule(b.W, b.H)
		}
	})
}

// panelCapsule is the folded panel: a ring of the plan, or a dot of the
// tone, and the line.
func panelCapsule(c *ui.Context, capsule *taskPanelCapsule, k *tokens, look taskPanelLook) ui.Element {
	color := toneColor(k, capsule.Tone)
	face := overlaySurface(ui.ButtonBase(c.Key("panel-capsule")).Shrink(0), k, panelCapsuleH/2, look.Alpha).Height(panelCapsuleH).Label(capsule.Text)
	// The overlay's notice, as it looks (overlay_face.go): its padding,
	// icon slot and text; it stays and changes as the tasks go.
	face.Padding(0, layout.PillPadX-layout.Border).MaxWidth(panelCapsuleW).DragWindow()
	if capsule.Tone == toneNeed {
		face.Border(1, k.Accent.Alpha(0.7))
	}
	face.Children(func() {
		ui.Row(c).Gap(layout.Gap).AlignItems(ui.Center).Height(panelCapsuleH).Children(func() {
			ui.Box(c).Size(layout.IconSlot, panelCapsuleH).Shrink(0).Center().Children(func() {
				if capsule.Tone == toneWork {
					panelRing(c, capsule.Fraction, color, look.Motion)
				} else {
					toneMark(c, k, capsule.Tone, layout.IconSize)
				}
			})
			ui.Text(c, capsule.Text).FontSize(layout.NoticeSize).TextColor(k.Text).SingleLine().Ellipsis("…").MinWidth(0)
			switch {
			case capsule.Hint != "" && capsule.Tone == toneNeed:
				// The one capsule the user must see at once: its key in the accent.
				ui.Text(c, capsule.Hint).FontSize(11).FontWeight(600).TextColor(ui.RGB(255, 255, 255)).Padding(1, 6).Radius(5).Background(k.Accent).SingleLine().Shrink(0)
			case capsule.Hint != "":
				ui.Text(c, capsule.Hint).FontSize(11).TextColor(k.Text2).Padding(1, 6).Radius(5).Background(ovInk(c, 0.1)).SingleLine().Shrink(0)
			}
		})
	})
	return face
}

// panelRing is a task's ring: the part of its plan done, and a turning
// arc while there is no plan.
func panelRing(c *ui.Context, fraction float32, color ui.Color, motion bool) {
	ui.Box(c.Key("ring")).Size(14, 14).Shrink(0).Draw(func(p *ui.Painter, r ui.Rect) {
		cx, cy, radius := r.X+r.W/2, r.Y+r.H/2, r.W/2-1.5
		p.StrokePath(new(ui.Path).Circle(cx, cy, radius), 2, color.Alpha(0.25))
		from, to := float32(0), fraction
		if fraction <= 0 {
			turn := float32(0)
			if motion {
				turn = float32(math.Mod(float64(p.Now().UnixMilli())/1200, 1))
				p.AnimationFrame()
			}
			from, to = turn, turn+0.28
		}
		if to > 1 {
			p.StrokePath(new(ui.Path).Circle(cx, cy, radius).Trim(from, 1), 2, color)
			p.StrokePath(new(ui.Path).Circle(cx, cy, radius).Trim(0, to-1), 2, color)
			return
		}
		p.StrokePath(new(ui.Path).Circle(cx, cy, radius).Trim(from, to), 2, color)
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
func panelCard(c *ui.Context, state *taskPanelViewState, actions taskPanelActions, local *tasksLocalUI, k *tokens) {
	ui.Row(c.Key("head")).DragWindow().Margin(-4, -6, 4, 0).Gap(8).AlignItems(ui.Center).Shrink(0).Children(func() {
		cardMark(c, tasksIcon, i18n.T("Task"), 1)
		cardTitle(c, i18n.T("Task")).SingleLine()
		ui.Spacer(c)
		recording := state.Draft.Voice != nil && (state.Draft.Voice.Recording || state.Draft.Recognizing)
		if state.Card != nil && cardCapsule(c.Key("new"), i18n.T("New task"), "", !recording && !state.Draft.Sending) {
			actions.newPanelTask()
		}
		if cardIconButton(c.Key("open-main"), i18n.T("Open in Voxt"), i18n.T("Open in Voxt"), icons.SquareArrowRightUp, !recording) {
			actions.panelOpenMain()
		}
		if cardIconButton(c.Key("close"), i18n.T("Close"), "", icons.Close, true) {
			actions.panelFold()
		}
	})
	if !sessionRow(c, state.Sessions, 0, actions, &local.sessions) {
		panelTabs(c, state, actions, k)
	}
	task := state.Card
	// On a request for a permission Esc is its "Don't allow".
	asks := task != nil && !state.Drafting && len(task.Asks) > 0 && len(task.Asks[0].Questions) == 0
	if state.Focused && !asks && c.Shortcut(0, ui.KeyEscape) {
		actions.panelFold()
	}
	if task == nil {
		ui.Spacer(c)
		ui.Column(c.Key("new-task-context")).Gap(6).Children(func() {
			ui.Text(c, i18n.T("New task")).FontWeight(600)
			cardNote(c, state.Draft.Folder).SingleLine().Ellipsis("…").Tooltip(state.Draft.Folder).Selectable()
			cardNote(c, i18n.T("macOS may show Voxt’s name when it blocks a task from reading another app’s data."))
		})
		draft := state.Draft
		draft.Folder = ""
		ui.Spacer(c)
		taskDraftField(c, &draft, i18n.T("What should it do?"), actions, local, func() {
			taskFollowUpControls(c, &draft, actions, local.draft)
		})
		return
	}
	taskCardHead(c, task)
	inline := state.Draft.To == task.ID && len(task.Asks) == 0
	var tools func()
	if inline && task.Give != "" {
		tools = func() {
			if task.CanInsert && cardIconButton(c.Key("insert"), i18n.T("Insert"), i18n.T("Insert"), icons.Pen, true) {
				actions.insertTaskAnswer(task.ID)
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
	body := ui.Scroll(c.Key("panel-body")).Grow(1).Shrink(1).MinHeight(0).TrackScroll(&local.panelScroll)
	body.Children(func() {
		content := ui.Column(c.Key("panel-content")).Gap(taskCardGap)
		content.Children(func() {
			// The turn of now is in sight as it begins, asks and ends, for
			// Insert to take what the user sees; from there they scroll.
			at := taskPanelAt{task.ID, task.Tone, taskTurns(c, task)}
			if at != local.panelAt {
				local.panelAt, local.panelScroll.Y = at, at.now
				c.Invalidate()
			}
			taskCardBody(c, task, actions, local, state.Focused && !state.Drafting, state.Question, tools)
		})
	})
	if inline {
		taskServicesBlock(c, task, actions)
		taskDraftField(c, &state.Draft, i18n.T("Say or type it"), actions, local, func() {
			taskFollowUpControls(c, &state.Draft, actions, local.draft)
		})
		return
	}
	taskCardFoot(c, task, &state.Draft, actions, local, state.Focused && !state.Drafting)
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
	lines := 8
	if draft.Voice != nil {
		lines = 3
	}
	field := ui.TextArea(c.Key("draft"), &local.draft).Label(i18n.T("Task")).Placeholder(placeholder).Lines(2, lines).Disabled(draft.Sending)
	field.OnChange(func() { actions.editTaskDraft(draft.To) })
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
		if draft.Recognizing || draft.Voice != nil && draft.Voice.Recording {
			return // Review the transcript before sending it.
		}
		if draft.CanStop && strings.TrimSpace(local.draft) == "" {
			if cardPrimary(c.Key("stop"), i18n.T("Stop"), i18n.T("Stop"), true) || c.Shortcut(ui.Cmd, ui.KeyPeriod) {
				actions.stopTask(draft.To)
			}
		} else if taskSendButton(c, draft, ready) {
			actions.sendTask()
		}
	})
}

func taskSendButton(c *ui.Context, draft *taskDraftViewState, ready bool) bool {
	if draft.Voice != nil {
		return cardPrimary(c.Key("send"), i18n.T("Send"), i18n.T("Send (Enter)"), ready)
	}
	return primaryButton(c.Key("send"), i18n.T("Send")).Disabled(!ready).Clicked()
}

// Stop only ends recording. The user reviews the draft before sending.
func taskFollowUpControls(c *ui.Context, draft *taskDraftViewState, actions tasksActions, text string) {
	if voice := draft.Voice; voice != nil {
		if draft.Recognizing {
			cardNote(c, i18n.T("Transcribing…"))
		} else if voice.Recording {
			if cardCapsule(c.Key("stop-recording"), i18n.T("Stop recording"), "", true) {
				actions.taskMicrophone()
			}
			cardWave(c, voice.Levels[:], voice.Wave, true, voice.Heard, voice.Motion, voice.Phase)
		} else if cardMicrophone(c, voice, i18n.T("Record"), i18n.T("Stop recording")) {
			actions.taskMicrophone()
		}
		if draft.Recognizing || voice.Recording {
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

func panelTabs(c *ui.Context, state *taskPanelViewState, actions taskPanelActions, k *tokens) {
	if len(state.Tabs) == 0 {
		return
	}
	locked := state.Draft.Voice != nil && (state.Draft.Voice.Recording || state.Draft.Recognizing)
	ui.ScrollHorizontal(c.Key("tabs")).Height(26).Shrink(0).Children(func() {
		ui.Row(c).Gap(6).AlignItems(ui.Center).Children(func() {
			for _, tab := range state.Tabs {
				chip := ui.ButtonBase(c.Key("tab-"+tab.ID)).Disabled(locked).Height(24).Padding(0, 9).Radius(12).Label(tab.Text).MinWidth(0).Shrink(1)
				background := ovInk(c, 0.06)
				if tab.Current {
					background = ovInk(c, 0.16)
				}
				chip.Background(background)
				chip.Children(func() {
					ui.Row(c).Gap(6).AlignItems(ui.Center).Children(func() {
						toneMark(c, k, tab.Tone, 12)
						ui.Text(c, tab.Text).FontSize(11.5).TextColor(k.Text).SingleLine().Ellipsis("…").MaxWidth(96)
					})
				})
				if chip.Clicked() {
					actions.panelShowTask(tab.ID)
				}
			}
		})
	})
	if !state.Focused || locked || state.Drafting {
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
