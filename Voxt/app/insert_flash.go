package main

// The text Voxt just inserted, lit up once where it went: nothing where the
// app does not say where that is.

import (
	"github.com/egoist/mygo"
	"github.com/sgl-project/sglang-omni/Voxt/internal/macx"
)

const (
	insertFlashPad = 3
	// insertFlashSettles is how long the app gets to lay the text out.
	insertFlashSettles = motionLeave
)

// flashInserted lights up text, at offset at of the focused field of the app
// pid; at -1: nobody saw it go in.
func (a *app) flashInserted(pid, at int, text string) {
	if at < 0 || text == "" || !a.overlayNative() {
		return
	}
	a.later(insertFlashSettles, func() {
		a.async(func() {
			frame, ok := macx.TextFrame(pid, at, text)
			if ok {
				a.post(func() { a.showInsertFlash(mygo.Rectangle(frame)) })
			}
		})
	})
}

func (a *app) showInsertFlash(text mygo.Rectangle) {
	area := mygo.Screen.DisplayMatching(text).WorkArea
	left, top := max(text.X-insertFlashPad, area.X), max(text.Y-insertFlashPad, area.Y)
	right, bottom := min(text.X+text.Width+insertFlashPad, area.X+area.Width), min(text.Y+text.Height+insertFlashPad, area.Y+area.Height)
	if right <= left || bottom <= top {
		return // scrolled away
	}
	win := mygo.NewWindow(floatingWindowOptions("Voxt inserted", right-left, bottom-top, insertFlashContent(a.prefs.Appearance.Palette, a.prefs.Overlay.Dark)))
	win.SetIgnoreMouseEvents(true)
	win.SetOpacity(0)
	showFloating(win, left, top)
	a.fadeSteps(motionQuick, func(part float64) { win.SetOpacity(part) })
	a.later(motionQuick+motionPanel, func() {
		a.fadeSteps(motionLeave, func(part float64) {
			if part < 1 {
				win.SetOpacity(1 - part)
				return
			}
			win.Destroy()
		})
	})
}
