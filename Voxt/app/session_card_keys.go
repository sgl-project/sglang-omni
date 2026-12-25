package main

// A result card's keys: holding ⌘ shows each on its button, and Return
// presses the main button where one can see it.

import (
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/macx"
)

const (
	// keyHintAfter is how long ⌘ is held before the keys show: a ⌘ of a
	// shortcut shows nothing. keyHintLook is how often it is looked at.
	keyHintAfter = 500 * time.Millisecond
	keyHintLook  = 100 * time.Millisecond
	// mainPressShows is how long the main button shows Return's press.
	mainPressShows = 110 * time.Millisecond
)

var commandDown = macx.CommandDown // tests set it

// watchCardKeys looks for a held ⌘ while a result card shows.
func (a *app) watchCardKeys() {
	if a.ov.keyWatch || !a.overlayNative() || !a.cardShowsKeys() {
		return
	}
	a.ov.keyWatch = true
	a.later(keyHintLook, func() {
		a.ov.keyWatch = false
		a.lookCardKeys(a.now())
		a.watchCardKeys()
	})
}

func (a *app) cardShowsKeys() bool {
	return a.ov.shown && a.ov.mode == ovAnswer && a.answer.open
}

// lookCardKeys shows the keys once ⌘ has been down for keyHintAfter, and
// hides them as it comes up.
func (a *app) lookCardKeys(now time.Time) {
	shown := false
	if commandDown() && a.cardShowsKeys() {
		if a.ov.commandAt.IsZero() {
			a.ov.commandAt = now
		}
		shown = now.Sub(a.ov.commandAt) >= keyHintAfter
	} else {
		a.ov.commandAt = time.Time{}
	}
	if shown == a.answer.ui.keys {
		return
	}
	a.answer.ui.keys = shown
	if a.ov.win != nil {
		a.ov.win.Invalidate()
	}
}

// pressCardMain shows the main button pressed and then does run, what
// Return does, while the same card is still there.
func (a *app) pressCardMain(run func()) {
	if !a.overlayMotion() {
		run()
		return
	}
	if a.answer.ui.mainPressed {
		return
	}
	a.answer.ui.mainPressed = true
	if a.ov.win != nil {
		a.ov.win.Invalidate()
	}
	id := a.answer.id
	a.later(mainPressShows, func() {
		if a.answer.id != id {
			return
		}
		a.answer.ui.mainPressed = false
		if a.answer.open {
			run()
		}
	})
}
