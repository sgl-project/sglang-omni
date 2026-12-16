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
	tasksActions // the page's: both show the same cards
	panelFold()
	panelOpenMain()
	panelShowTask(id string)
	panelHovered(on bool)
	panelMeasured(open bool, w, h float32)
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
	ui.Column(c).Width(panelCardW + 2*layout.Pad).FillHeight().Padding(layout.Pad).AlignItems(ui.Start).Children(func() {
		var face ui.Element
		if !state.Open {
			face = panelCapsule(c, &state.Capsule, k, look)
		} else {
			face = overlaySurface(ui.Column(c.Key("panel-face")).Shrink(0), k, look.Radius, look.Alpha).Width(panelCardW).MaxHeight(panelCardMaxH).
				Padding(12, 14, 14, 14).Gap(10)
			face.DragWindow().Children(func() { panelCard(c, state, actions, local, k) })
		}
		actions.panelHovered(face.Hovered())
		if b := face.Bounds(); b.W > 0 {
			actions.panelMeasured(state.Open, b.W, b.H)
		}
	})
}

// panelCapsule is the folded panel: a ring of the plan, or a dot of the
// tone, and the line; a dot alone a while after a task ended.
func panelCapsule(c *ui.Context, capsule *taskPanelCapsule, k *tokens, look taskPanelLook) ui.Element {
	color := toneColor(k, capsule.Tone)
	face := overlaySurface(ui.ButtonBase(c.Key("panel-capsule")).Shrink(0), k, panelCapsuleH/2, look.Alpha).Height(panelCapsuleH).Label(capsule.Text)
	if capsule.Dot {
		return face.Width(panelCapsuleH).Center().Children(func() { toneMark(c, k, capsule.Tone, layout.IconSize) })
	}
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
	ui.Row(c.Key("head")).Margin(-4, -6, 4, 0).Gap(8).AlignItems(ui.Center).Shrink(0).Children(func() {
		ui.Icon(c, tasksIcon.Bold).Size(18, 18).TextColor(ovIcon(c)).Shrink(0)
		ui.Text(c, i18n.T("Task")).FontWeight(600).SingleLine()
		ui.Spacer(c)
		if cardIconButton(c.Key("open-main"), i18n.T("Open in Voxt"), i18n.T("Open in Voxt"), icons.SquareArrowRightUp, true) {
			actions.panelOpenMain()
		}
		if cardIconButton(c.Key("close"), i18n.T("Close"), "", icons.Close, true) {
			actions.panelFold()
		}
	})
	task := state.Card
	// On a request for a permission Esc is its "Don't allow".
	asks := task != nil && !state.Drafting && len(task.Asks) > 0 && len(task.Asks[0].Questions) == 0
	if state.Focused && !asks && c.Shortcut(0, ui.KeyEscape) {
		actions.panelFold()
	}
	if task == nil {
		taskDraftField(c, &state.Draft, i18n.T("What should it do?"), actions, local, func() {
			ui.Text(c, i18n.T("⏎ Send · ⇧⏎ New line · Esc Later")).FontSize(11.5).TextColor(k.Text2).SingleLine().Ellipsis("…").MinWidth(0)
		})
		return
	}
	panelTabs(c, state, actions, k)
	taskCardHead(c, task)
	body := ui.Scroll(c.Key("panel-body")).Shrink(1).MinHeight(0).TrackScroll(&local.panelScroll)
	var content ui.Element
	body.Children(func() {
		content = ui.Column(c.Key("panel-content")).Gap(taskCardGap)
		content.Children(func() {
			// The turn of now is in sight as it begins, asks and ends, for
			// Insert to take what the user sees; from there they scroll.
			at := taskPanelAt{task.ID, task.Tone, taskTurns(c, task)}
			if at != local.panelAt {
				local.panelAt, local.panelScroll.Y = at, at.now
				c.Invalidate()
			}
			taskCardBody(c, task, actions, local, state.Focused && !state.Drafting, state.Question)
		})
	})
	// Cut off at the card's height: a fade where it is cut says there is
	// more below (the previous frame's sizes).
	if content.Bounds().H > body.Bounds().H+1 {
		face := k.OverlayFace
		body.DrawOver(func(p *ui.Painter, r ui.Rect) {
			p.FillGradient(ui.Rect{X: r.X, Y: r.Y + r.H - 28, W: r.W, H: 28}, ui.LinearGradient{From: face.Alpha(0), To: face.Alpha(0.95), Angle: 180}, 0)
		})
	}
	taskCardFoot(c, task, &state.Draft, actions, local, state.Focused && !state.Drafting)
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
	label := i18n.T("Make it a new task")
	if strings.TrimSpace(text) == "" {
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
	ui.Row(c.Key("tabs")).Gap(6).AlignItems(ui.Center).Shrink(0).Children(func() {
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
		if state.More != "" {
			ui.Text(c, state.More).FontSize(11.5).TextColor(k.Text2).SingleLine()
		}
	})
	if !state.Focused || locked {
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
