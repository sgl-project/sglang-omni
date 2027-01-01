package main

// The kit's side panels (ui_kit.go): an inline column beside the page when
// it fits, else a drawer under the header.

import (
	"github.com/egoist/mygo/ui"
)

// ---- Side panels ----

// pageWidth is the width of the page beside the sidebar (or the rail).
func (a *app) pageWidth(c *ui.Context) float32 {
	t := c.Theme()
	w, _ := c.Size()
	side := a.navUI.sideW
	if a.railMode() {
		side = px(t, railWidth)
	}
	return w - side
}

// sidePanel shows fn in a side panel w wide, at the right of the page:
// beside the main column when inline (a hairline, then a scrolling
// column; call it inside the page's body row), or else as a drawer over
// the page, under its header, which a click outside or Escape closes
// (close may be nil: then only the panel's own controls close it).
func sidePanel(c *ui.Context, key string, w float32, inline bool, label string, close func(), fn func()) {
	t := c.Theme()
	k := tok(t)
	if inline {
		ui.Box(c).Width(1).BorderWidth(0, 0, 0, hairline).BorderColor(k.Line).Shrink(0)
		ui.Scroll(c.Key(key)).Width(w).Shrink(0).Label(label).Children(fn)
		return
	}
	ui.Overlay(c, func() {
		_, h := c.Size()
		panel := ui.Scroll(c.Key(key+"-drawer")).Absolute().Right(0).Top(titleBarHeight).Width(w).
			Height(h-titleBarHeight).Background(k.Bg).BorderWidth(0, 0, 0, hairline).BorderColor(k.Line).
			Shadow(-8, 0, 24, 0, k.Shade(.3)).Label(label)
		panel.Children(fn)
		if close != nil && (panel.PressedOutside() || panel.OverlayShortcut(0, ui.KeyEscape)) {
			close()
		}
	})
}

// panelState is a page's side panel (an inspector, a list, a step's
// settings): shown beside the main column when both fit, else hidden and
// opened by its toggle as a drawer over the page.
type panelState struct {
	open, set bool // the toggle's choice, once it was used
}
