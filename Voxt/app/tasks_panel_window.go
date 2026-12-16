package main

// The task panel's window: a panel (mygo.WindowOptions.Panel), as the
// windows of launchers are, so it floats over every app and full screen,
// takes the keyboard without bringing Voxt in front, and gives it back to
// the app in front when it lets go. It sits where Voxt's overlay shows,
// moved as far as the user dragged the answer card or the panel, and is
// as large as what it shows: its face reports its size (panelMeasured).

import (
	"time"

	"github.com/egoist/mygo"
	"github.com/sgl-project/sglang-omni/Voxt/internal/hotkey"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/overlay/layout"
)

// The panel's face: a card as wide as panelCardW, at most panelCardMaxH
// high; a capsule panelCapsuleH high, its width the text's.
const (
	panelCardW     = 360
	panelCardMaxH  = 480
	panelCapsuleH  = 36
	panelCapsuleW  = 300 // at most
	panelGuessCard = 180 // a card's height before its face measured it
)

type taskPanelWindow struct {
	w           *mygo.Window
	shown, key  bool
	frame, area mygo.Rectangle
	// note (Xinhao Tan): the card's and the capsule's measured sizes stay apart, so a fold keeps the card's and the next open needs no guess.
	cardW, cardH, capsuleW, capsuleH int
	style                            mygo.VibrancyStyle
}

// panelVisible says whether the panel shows now.
func (a *app) panelVisible() bool {
	has := a.panel.draft || len(a.panelTasks()) > 0
	covered := (a.ov.mode == ovAnswer || a.box.open) && !a.taskInFront()
	return a.prefs.Features.TasksOn && has && !covered && (!a.panelRecording() || a.taskVoiceOnCard()) && !a.tasksWatched() && !a.quitting
}

// syncTaskPanel shows, hides, places and focuses the panel's window. Main thread.
func (a *app) syncTaskPanel() {
	pw := &a.panel.win
	if !a.panelVisible() {
		if pw.w != nil && pw.shown {
			pw.w.Hide()
		}
		pw.shown, pw.key = false, false
		if a.panel.keyed && !a.panel.draft {
			a.panel.keyed = false
		}
		return
	}
	if !a.overlayNative() {
		return // tests: the state is enough
	}
	if pw.w == nil {
		content := taskPanelContent(func() taskPanelViewState { return a.taskPanelModel(time.Now()) }, a, &a.tasksUI, a.taskPanelLook)
		options := cardWindowOptions(i18n.T("Task"), panelCardW+2*layout.Pad, panelGuessCard+2*layout.Pad, content)
		options.Panel = true
		options.Vibrancy = mygo.VibrancyHUD
		pw.w = mygo.NewWindow(options)
		pw.w.SetVisibleOnAllWorkspaces(true)
		pw.w.OnMove(func() { a.post(a.panelMoved) })
		pw.w.OnFocus(func() { a.post(func() { a.panelFocused(true) }) })
		pw.w.OnBlur(func() { a.post(func() { a.panelFocused(false) }) })
	}
	if !pw.shown {
		pw.area = a.overlayArea()
	}
	if frame := a.panelFrame(); frame != pw.frame {
		pw.frame = frame
		pw.w.SetContentBounds(frame)
	}
	radius := float32(faceRadius(a.prefs.Overlay, ovAnswer, pw.frame.Height))
	if !a.panel.open {
		radius = panelCapsuleH / 2
	}
	if style := floatingVibrancyStyle(radius, a.prefs.Overlay.Dark); style != pw.style {
		pw.style = style
		pw.w.SetVibrancyStyle(style)
	}
	pw.w.Invalidate()
	if !pw.shown {
		showFloating(pw.w, pw.frame.X, pw.frame.Y)
		pw.shown = true
	}
	switch {
	case a.panel.keyed && !pw.key:
		pw.w.Focus() // a panel: the keyboard, and the app in front stays in front
		pw.key = true
	case !a.panel.keyed && pw.key:
		// The keyboard goes back to the app in front: a panel that hides
		// gives it back; shown again, it does not take it.
		pw.w.Hide()
		pw.w.ShowInactive()
		pw.key = false
	}
}

func (a *app) taskPanelLook() taskPanelLook {
	return taskPanelLook{Palette: a.prefs.Appearance.Palette, Dark: a.prefs.Overlay.Dark, Radius: faceRadius(a.prefs.Overlay, ovAnswer, panelGuessCard),
		Alpha: layout.FaceAlpha(a.prefs.Overlay), Motion: a.overlayMotion()}
}

// panelFace is the face's size now: as measured for what shows, or a guess.
func (a *app) panelFace() (int, int) {
	pw := &a.panel.win
	switch {
	case a.panel.open && pw.cardW > 0:
		return pw.cardW, pw.cardH
	case a.panel.open:
		return panelCardW, panelGuessCard
	case pw.capsuleW > 0:
		return pw.capsuleW, pw.capsuleH
	default:
		return 160, panelCapsuleH
	}
}

// panelFrame is where the window goes: at the overlay's place, as far as
// the user moved it, on the screen.
func (a *app) panelFrame() mygo.Rectangle {
	pw := &a.panel.win
	w, h := a.panelFace()
	frame := layout.Frame(pw.area, a.prefs.Overlay, w, h)
	frame.X, frame.Y = frame.X+a.ov.cardDragged.x, frame.Y+a.ov.cardDragged.y
	return a.onScreen(frame, pw.area)
}

// panelMeasured is the face's size as drawn: the window follows it.
func (a *app) panelMeasured(open bool, w, h float32) {
	pw := &a.panel.win
	fw, fh := int(w+0.5), min(int(h+0.5), panelCardMaxH)
	width, height := &pw.capsuleW, &pw.capsuleH
	if open {
		width, height = &pw.cardW, &pw.cardH
	} else {
	}
	if open != a.panel.open || fw <= 0 || fh <= 0 || fw == *width && fh == *height {
		return
	}
	*width, *height = fw, fh
	a.post(a.syncTaskPanel)
}

// panelMoved keeps where the user dragged the panel, which the answer
// card takes too: one place for Voxt's cards.
func (a *app) panelMoved() {
	pw := &a.panel.win
	if pw.w == nil || !pw.shown {
		return
	}
	bounds := pw.w.ContentBounds()
	if bounds.X == pw.frame.X && bounds.Y == pw.frame.Y {
		return // its own move
	}
	pw.area = mygo.Screen.DisplayMatching(bounds).WorkArea
	w, h := a.panelFace()
	anchor := layout.Frame(pw.area, a.prefs.Overlay, w, h)
	a.ov.cardDragged.x, a.ov.cardDragged.y, a.ov.cardDraggedSet = bounds.X-anchor.X, bounds.Y-anchor.Y, true
	pw.frame.X, pw.frame.Y = bounds.X, bounds.Y
}

// panelLetterKeys reports whether r and c act on the panel: they bind while the pointer is on a
// card with an answer, as for the answer card (wall 146).
func (a *app) panelLetterKeys() bool {
	if !a.panel.hover || !a.panel.open || a.panel.draft || !a.panelVisible() {
		return false
	}
	item := a.task(a.panel.current)
	return item != nil && taskGives(item.snap)
}

// panelLetter is r or c on the panel's card.
func (a *app) panelLetter(action string) {
	switch action {
	case hotkey.CardInsert:
		a.insertTaskAnswer(a.panel.current)
	case hotkey.CardCopy:
		a.copyTaskAnswer(a.panel.current)
	}
}

func (a *app) closeTaskPanel() {
	if a.panel.win.w != nil {
		a.panel.win.w.Destroy()
		a.panel.win.w, a.panel.win.shown, a.panel.win.key = nil, false, false
	}
}
