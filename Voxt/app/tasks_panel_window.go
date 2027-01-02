package main

// Show the floating card without activating Voxt. On the desktop an
// ordinary window takes the keyboard on click. Like the Rewrite card,
// use a panel only over another application's full-screen Space.

import (
	"cmp"
	"time"

	"github.com/egoist/mygo"
	"github.com/sgl-project/sglang-omni/Voxt/internal/harness"
	"github.com/sgl-project/sglang-omni/Voxt/internal/hotkey"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/overlay/layout"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

const (
	panelCardW    = 462
	panelCardH    = 380
	panelDraftH   = 196
	panelCapsuleH = 36
	panelCapsuleW = 300 // at most
)

type taskPanelWindow struct {
	w, spare              *mygo.Window
	card, spareFullscreen bool
	shown, key            bool
	fullscreenPanel       bool
	frame, area           mygo.Rectangle
	scale                 float64
	resize                cardResize
	drag                  *taskPanelDrag
	capsuleW, capsuleH    int
	style                 mygo.VibrancyStyle
}

func (a *app) showTaskCapsule() bool {
	if !a.prefs.Features.TaskCapsule {
		return false
	}
	if a.panel.draft || a.hasTaskDraft() {
		return true
	}
	for _, item := range a.panelTasks() {
		if !item.background || item.visibleSnapshot().State == harness.Asking {
			return true
		}
	}
	return false
}

func (a *app) panelVisible() bool {
	return (a.panel.open || a.showTaskCapsule()) && a.panelAvailable()
}

func (a *app) panelAvailable() bool {
	has := a.panel.draft || len(a.panelTasks()) > 0
	covered := (a.ov.mode == ovAnswer || a.box.open) && !a.taskInFront()
	return a.prefs.Features.TasksOn && has && !covered && (!a.panelRecording() || a.taskVoiceOnCard()) && !a.tasksWatched() && !a.quitting
}

func taskPanelWindowOptions(content mygo.Content, fullscreen, card bool) mygo.WindowOptions {
	options := cardWindowOptions(i18n.T("Vocode"), panelCardW+2*layout.Pad, panelCardH+2*layout.Pad, content)
	options.Panel = fullscreen
	// The folded capsule draws its own fill and shadow. A window-wide HUD
	// would put an opaque rounded backdrop around it, so only an open card
	// gets the material.
	if card {
		options.Vibrancy = mygo.VibrancyHUD
	}
	return options
}

func (a *app) newTaskPanelWindow(fullscreen bool) {
	pw := &a.panel.win
	var w *mygo.Window
	content := taskPanelContent(func() (taskPanelViewState, bool) {
		if w == nil || pw.w != w || pw.card != a.panel.open {
			return taskPanelViewState{}, false
		}
		return a.taskPanelModel(time.Now()), true
	}, a, &a.tasksUI, a.taskPanelLook)
	options := taskPanelWindowOptions(content, fullscreen, pw.card)
	scaled := scaledCardFrame(mygo.Rectangle{Width: options.Width, Height: options.Height}, a.prefs.Appearance.Scale)
	options.Width, options.Height = scaled.Width, scaled.Height
	// The capsule accepts clicks and drags without taking the editor's keyboard.
	options.NonActivating = !pw.card
	w = mygo.NewWindow(options)
	pw.w, pw.fullscreenPanel = w, fullscreen
	w.OnFileDrop(func(e *mygo.FileDropEvent) {
		if pw.w == w && pw.shown && pw.card && a.panel.open && a.panel.current == "" && a.panel.draft {
			a.dropTaskPaths(e.Paths)
		}
	})
	w.SetVisibleOnAllWorkspaces(true)
	w.OnMove(func() {
		a.post(func() {
			if pw.w == w {
				a.panelMoved()
			}
		})
	})
	// AppKit may have switched windows again before the callback runs.
	// Read the current key window instead of replaying stale focus events.
	changed := func() {
		a.post(func() {
			if pw.w != w || !pw.shown {
				return
			}
			pw.key = w.IsFocused()
			a.panelFocused(pw.key)
		})
	}
	w.OnFocus(changed)
	w.OnBlur(changed)
}

// syncTaskPanel shows, hides, places and focuses the panel's window. Main thread.
func (a *app) syncTaskPanel() {
	a.pruneTaskResults()
	pw := &a.panel.win
	available := a.panelAvailable()
	if available {
		a.syncCapsule()
	}
	visible := available && (a.panel.open || a.showTaskCapsule())
	if !visible || pw.drag != nil && pw.drag.open != a.panel.open {
		pw.drag = nil
	}
	if !visible {
		a.panel.hover = false
		if pw.w != nil && pw.shown {
			pw.w.Hide()
		}
		if pw.fullscreenPanel || pw.spareFullscreen {
			a.closeTaskPanel()
		}
		pw.shown, pw.key = false, false
		if a.panel.keyed && !a.panel.draft {
			a.panel.keyed = false
		}
		return
	}
	a.panelMoved() // a frame from a stale place would move it back
	if !a.overlayNative() {
		return // tests: the state is enough
	}
	if !pw.shown {
		pw.area = a.overlayArea()
	}
	// Resizing a visible capsule can stretch its last frame over the card.
	// Prepare the other surface at its own size before retiring this one.
	var previous *mygo.Window
	if pw.w != nil && pw.card != a.panel.open {
		previous = pw.w
		pw.w, pw.spare = pw.spare, pw.w
		pw.fullscreenPanel, pw.spareFullscreen = pw.spareFullscreen, pw.fullscreenPanel
		pw.shown, pw.key = false, false
	}
	pw.card = a.panel.open
	fresh := pw.w == nil || previous != nil
	if pw.w == nil {
		a.newTaskPanelWindow(false)
	}
	frame := a.panelFrame()
	radius := float32(faceRadius(a.prefs.Overlay, ovAnswer, frame.Height))
	if !a.panel.open {
		radius = panelCapsuleH / 2
	}
	if style := floatingVibrancyStyle(radius, a.prefs.Overlay.Dark); fresh || style != pw.style {
		pw.style = style
		pw.w.SetVibrancyStyle(style)
	}
	// SetContentBounds can draw synchronously with the new corner radius.
	scale := a.prefs.Appearance.Scale
	if fresh || frame != pw.frame || scale != pw.scale {
		pw.frame, pw.scale = frame, scale
		pw.w.SetContentBounds(scaledCardFrame(frame, scale))
	}
	pw.w.Invalidate()
	if !pw.shown {
		showFloating(pw.w, pw.frame.X, pw.frame.Y)
		if !pw.fullscreenPanel && !pw.w.IsOnActiveSpace() {
			pw.w.Destroy()
			a.newTaskPanelWindow(true)
			pw.w.SetVibrancyStyle(pw.style)
			pw.w.SetContentBounds(scaledCardFrame(frame, a.prefs.Appearance.Scale))
			showFloating(pw.w, frame.X, frame.Y)
		}
		pw.shown = true
		if previous != nil {
			previous.Hide()
		}
	}
	switch {
	case a.panel.keyed && !pw.key:
		pw.w.Focus()
		pw.key = true
	case !a.panel.keyed && pw.key:
		// Explicit release after folding or answering. A native blur
		// already released the keyboard and needs no hide/show cycle.
		pw.w.Hide()
		pw.w.ShowInactive()
		pw.key = false
	}
}

func (a *app) taskPanelLook() taskPanelLook {
	return taskPanelLook{Palette: a.prefs.Appearance.Palette, CardTint: a.prefs.Appearance.CardTint, Dark: a.prefs.Overlay.Dark, Black: a.prefs.Appearance.Theme == settings.ThemeBlack, Radius: faceRadius(a.prefs.Overlay, ovAnswer, panelCardH),
		Alpha: layout.FaceAlpha(a.prefs.Overlay.Opacity), Motion: a.overlayMotion(), scale: a.prefs.Appearance.Scale}
}

func (a *app) quickTaskPreview() bool {
	return a.tasks.quick && a.panel.open && a.panel.draft && a.panel.current == "" && a.tasks.to == "" && !a.tasksWatched() && !a.tasks.sglive
}

func (a *app) panelFace() (int, int) {
	pw := &a.panel.win
	switch {
	case a.quickTaskPreview():
		h := 132 + a.taskInputsView().height()
		if a.tasks.selection.Text != "" {
			h += 60
		}
		if a.tasks.problem != nil || a.tasks.missing || a.tasks.noKey || !a.prefs.Features.TaskTold || a.tasks.setup.busy {
			h += 260
		}
		return fitSessionFace(508, h, pw.area)
	case a.panel.open:
		card := taskCardWindow{a}
		frame := a.prefs.Features.CardFrames[card.sizeKey()]
		if pw.resize.edges != 0 {
			frame = pw.resize.frame
		} else {
			h := panelCardH
			if a.panel.current == "" {
				h = panelDraftH
			}
			frame.W, frame.H = cmp.Or(frame.W, panelCardW), cmp.Or(frame.H, h)
		}
		minW, minH := card.minFace()
		w, h := layout.FitFace(frame.W, frame.H, minW, minH, pw.area, a.prefs.Overlay.Margin)
		if a.prefs.Features.SessionsOn && pw.resize.edges == 0 {
			w = a.sessionWidth(pw.area)
			if a.sharedSessionFace() {
				h = a.sessionHeight(pw.area)
			}
		}
		if a.panel.current == "" && a.tasks.inputs != nil {
			h += a.taskInputsView().height()
		}
		return fitSessionFace(w, h, pw.area)
	case pw.capsuleW > 0:
		return pw.capsuleW, pw.capsuleH
	default:
		return 160, panelCapsuleH
	}
}

// Keep the bottom of a new voice draft above the Dock as the draft grows.
func (a *app) panelFrame() mygo.Rectangle {
	pw := &a.panel.win
	w, h := a.panelFace()
	frame := a.voiceFrame(pw.area, w, h)
	if a.quickTaskPreview() && !a.hold.on && pw.area.Width > 0 && pw.area.Height > 0 {
		if _, placed := a.prefs.Panel.Place(a.screens[pw.area]); !placed {
			native := scaledCardFrame(frame, a.prefs.Appearance.Scale)
			frame.X = pw.area.X + (pw.area.Width-native.Width)/2
			// WorkArea already excludes the Dock. Leave one more Dock height
			// plus 8 points below the visible face, excluding its shadow.
			dock := a.bottomInsets[pw.area]
			if dock == 0 {
				dock = 59 // Hidden or side Dock.
			}
			pad := scaledCardFrame(mygo.Rectangle{Height: layout.Pad}, a.prefs.Appearance.Scale).Height
			frame.Y = pw.area.Y + pw.area.Height - dock - 8 - native.Height + pad
			frame = a.onScreen(frame, pw.area)
		}
	}
	if pw.resize.edges != 0 && a.panel.open {
		return pw.resize.resizedFrame(frame) // on the screen once let go
	}
	return frame
}

func (a *app) measureTaskCapsule(w, h float32) {
	pw := &a.panel.win
	fw, fh := int(w+0.5), int(h+0.5)
	if a.panel.open || fw <= 0 || fh <= 0 || fw == pw.capsuleW && fh == pw.capsuleH {
		return
	}
	pw.capsuleW, pw.capsuleH = fw, fh
	a.post(a.syncTaskPanel)
}

// panelMoved keeps where the user dragged the panel, which the answer
// card takes too: one place for Voxt's cards.
func (a *app) panelMoved() {
	pw := &a.panel.win
	// A resize, and a drag by a tab or the capsule, move the window themselves.
	if pw.w == nil || !pw.shown || pw.resize.edges != 0 || pw.drag != nil {
		return
	}
	a.cardDragged(pw.w, pw.frame, pw.area, func(bounds mygo.Rectangle) {
		a.holdCard(bounds, &pw.frame, &pw.area)
	})
}

// panelLetterKeys reports whether r and c act on the panel: they bind while the pointer is on a
// card with an answer, as for the answer card (wall 146).
func (a *app) panelLetterKeys() bool {
	if !a.panel.hover || !a.panel.open || a.panel.keyed || a.panel.draft || a.protectChat() || !a.panelVisible() {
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
	if a.panel.win.spare != nil {
		a.panel.win.spare.Destroy()
		a.panel.win.spare = nil
	}
	a.panel.win.fullscreenPanel, a.panel.win.spareFullscreen = false, false
	if a.panel.win.w != nil {
		a.panel.win.w.Destroy()
		a.panel.win.w, a.panel.win.shown, a.panel.win.key = nil, false, false
	}
}
