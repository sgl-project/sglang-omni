package main

// How the Ask card closes, and how it and the overlay give each other their
// place: the voice panel has two windows, and one at a time shows.

import (
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/overlay/layout"
)

// panelFade is how long one window of the voice panel takes to fade into the other.
const panelFade = 120 * time.Millisecond

// boxLast is what the card showed last, while its window closes.
type boxLast struct {
	closing bool
	state   rewriteBoxViewState
	ui      rewriteBoxLocalUI
}

// foldBoxWindow closes the window as the result card does: it rolls up
// and fades (sheetFace). It says whether it does; not with less motion.
func (a *app) foldBoxWindow() bool {
	last, ok := a.fadeBoxWindow(layout.CardFold)
	if ok {
		last.ui.face.foldAt = time.Now()
	}
	return ok
}

// boxGivesPlace fades the window out while the recording's bar fades in at its place.
func (a *app) boxGivesPlace() {
	if _, ok := a.fadeBoxWindow(panelFade); ok {
		a.ov.fadeIn = true
	}
}

// fadeBoxWindow fades the window out over d and closes it. It draws what it
// shows now until then.
func (a *app) fadeBoxWindow(d time.Duration) (*boxLast, bool) {
	win, last := a.box.win, a.box.last
	if win == nil || last == nil || !a.box.winShown || !a.overlayMotion() {
		return nil, false
	}
	last.state, last.ui = a.boxViewState(), a.box.ui
	if last.state.Card != nil {
		last.state.Card = cloneSessionOverlayViewState(sessionOverlayViewState{Card: last.state.Card}).Card
	}
	last.closing = true
	win.SetIgnoreMouseEvents(true)
	win.Invalidate()
	a.fadeSteps(d, func(part float64) {
		if part < 1 {
			win.SetOpacity(1 - part)
			return
		}
		win.Destroy()
	})
	a.box.win, a.box.winShown = nil, false
	return last, true
}

// overlayGivesPlace hides the overlay, whose place the Ask card takes: over
// panelFade with fade, else at once.
func (a *app) overlayGivesPlace(fade bool) {
	if !a.ov.visible || a.ov.givingPlace == a.ov.fade {
		return
	}
	a.ov.fade++
	sequence := a.ov.fade
	a.ov.givingPlace, a.ov.shown = sequence, false
	hide := func() {
		a.ov.visible = false
		if a.ov.win != nil {
			a.ov.win.Hide()
		}
	}
	if !fade || a.ov.win == nil {
		hide()
		return
	}
	a.ov.passThrough = true
	a.ov.win.SetIgnoreMouseEvents(true)
	a.fadeSteps(panelFade, func(part float64) {
		switch {
		case a.ov.fade != sequence || a.ov.shown || a.ov.win == nil:
		case part < 1:
			a.ov.win.SetOpacity(1 - part)
		default:
			hide()
		}
	})
}

// fadeSteps calls step at each frame of d with the part of it that is over,
// at the end with 1.
func (a *app) fadeSteps(d time.Duration, step func(part float64)) {
	for at := frameTime; at < d; at += frameTime {
		a.later(at, func() { step(at.Seconds() / d.Seconds()) })
	}
	a.later(d, func() { step(1) })
}
