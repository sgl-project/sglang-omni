package main

import (
	"time"

	"github.com/egoist/mygo"
	"github.com/sgl-project/sglang-omni/Voxt/internal/compose"
	"github.com/sgl-project/sglang-omni/Voxt/internal/overlay/layout"
)

func langMenuHeight() int {
	return sessionLanguageMenuHeight(len(compose.TargetLanguages))
}

func langMenuFrame(card mygo.Rectangle, top bool) mygo.Rectangle {
	return sessionLanguageMenuFrame(card, top, len(compose.TargetLanguages))
}

func (a *app) langMenuWanted() bool {
	if a.answer.ui.langOpen && a.answer.ui.pillMenu && !a.answer.ui.thinkMenu {
		_, pill, recording := a.recordingPill()
		return recording && pill.LangText != "" && pill.CanSwitch
	}
	if !a.answer.ui.langOpen || !a.ov.shown {
		return false
	}
	if a.answer.ui.pillMenu {
		return a.ov.mode == ovWorking && a.ov.projection.view.Pill.CanThink
	}
	card := a.ov.projection.view.Card
	return a.ov.mode == ovAnswer && card != nil &&
		(a.answer.ui.resultMenu || a.answer.ui.thinkMenu && card.CanThink || !a.answer.ui.thinkMenu && card.CanLanguage)
}

// recordingPill is the recording's bar and where it is.
func (a *app) recordingPill() (mygo.Rectangle, *sessionPillViewState, bool) {
	return a.ov.frame, &a.ov.projection.view.Pill, a.ov.shown && a.ov.mode == ovRecording
}

func (a *app) syncLangMenu() {
	a.refreshSessionOverlay(time.Now())
	menu := &a.ov.lang
	if !a.langMenuWanted() || a.ov.projection.view.Menu == nil {
		if !a.ov.shown || a.ov.mode != ovAnswer || a.answer.ui.pillMenu {
			a.answer.ui.resultMenu = false
			a.answer.ui.langOpen, a.answer.ui.thinkMenu, a.answer.ui.pillMenu = false, false, false
		}
		if menu.shown {
			menu.shown = false
			a.hideLangMenu()
		}
		return
	}
	state, down := a.ov.projection.view.Menu, a.voiceOpensDown(a.ov.area)
	frame := langMenuFrame(a.ov.frame, down)
	if a.answer.ui.pillMenu {
		pill := a.ov.frame
		if !a.answer.ui.thinkMenu {
			pill, _, _ = a.recordingPill()
		}
		frame = pillMenuFrame(pill, down, len(state.Options))
	} else if a.answer.ui.thinkMenu || a.answer.ui.resultMenu {
		frame = thinkMenuFrame(frame, down, len(state.Options))
	} else if a.ov.projection.view.Card.ShowThinking {
		frame.X -= layout.CardBtn + layout.CardHeadGap
	}
	moved := frame != menu.frame || !menu.shown
	menu.frame = frame
	if a.answer.ui.thinkMenu || a.answer.ui.resultMenu {
		a.ov.ui.langScroll.Y = 0
	} else if !menu.shown {
		a.ov.ui.langScroll.Y = float32(max(0, state.SelectedIndex*ovLangRowH-langMenuHeight()/2))
	}
	opens := !menu.shown
	menu.shown = true
	if !a.overlayNative() {
		return
	}
	menu.last = *state
	if menu.win == nil {
		content := sessionLanguageMenuContent(
			func() sessionMenuViewState {
				a.refreshSessionOverlay(time.Now())
				if a.ov.projection.view.Menu == nil || !menu.shown {
					return menu.last // on its way out
				}
				return *a.ov.projection.view.Menu
			},
			func() string { return a.prefs.Appearance.Palette },
			func() bool { return a.prefs.Overlay.Dark },
			a,
			&a.ov.ui,
		)
		menu.win = mygo.NewWindow(floatingWindowOptions("Voxt languages", frame.Width, frame.Height, hudContent(content)))
	}
	if moved {
		menu.win.SetContentBounds(frame)
	}
	if opens {
		a.ov.ui.langMotion = menuMotion{down: down}
		if a.overlayMotion() {
			a.ov.ui.langMotion.opened = time.Now()
		}
		menu.win.SetIgnoreMouseEvents(false)
	}
	menu.win.Invalidate()
	showFloating(menu.win, frame.X, frame.Y)
}

// hideLangMenu hides the menu's window, once it has faded.
func (a *app) hideLangMenu() {
	menu := &a.ov.lang
	if menu.win == nil {
		return
	}
	if !a.overlayMotion() {
		menu.win.Hide()
		return
	}
	closed := time.Now()
	a.ov.ui.langMotion.closed = closed
	menu.win.SetIgnoreMouseEvents(true)
	menu.win.Invalidate()
	a.later(motionLeave, func() {
		if menu.win != nil && !menu.shown && a.ov.ui.langMotion.closed.Equal(closed) {
			menu.win.Hide()
		}
	})
}

func (a *app) closeLangWindow() {
	if a.ov.lang.win != nil {
		a.ov.lang.win.Destroy()
		a.ov.lang.win = nil
	}
	a.ov.lang.shown = false
}
