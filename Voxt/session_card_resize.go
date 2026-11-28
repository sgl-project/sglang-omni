package main

// The answer card resized from its edges and corners (wall 145): the
// edges a press holds follow the pointer, the others stay where they
// are, and the size is saved for the card's feature when it lets go.

import (
	"github.com/egoist/mygo"
	"github.com/sgl-project/sglang-omni/Voxt/internal/overlay/layout"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

// The card's edges a resize handle holds.
const (
	cardEdgeLeft uint8 = 1 << iota
	cardEdgeRight
	cardEdgeTop
	cardEdgeBottom
)

// cardResizeBodyMin is the least text a resized card keeps.
const cardResizeBodyMin = 40

// cardResize is a resize of the answer card in progress.
type cardResize struct {
	edges  uint8
	from   mygo.Rectangle // the window when the press began
	w, h   int            // the card then
	start  mygo.Point     // the pointer on the screen then
	dx, dy float32        // the pointer's travel, where there is no screen (tests)
	frame  settings.CardFrame
}

// overlayCursor is the pointer on the screen. The window moves under the
// pointer as a left or top edge follows it, so the travel is measured on
// the screen, not in the window.
var overlayCursor = func() mygo.Point { return mygo.Screen.CursorScreenPoint() }

// cardFrame is the size the user gave kind's card: the one being dragged
// to, or the saved one.
func (a *app) cardFrame(kind string) settings.CardFrame {
	if a.ov.resize.edges != 0 {
		return a.ov.resize.frame
	}
	return a.prefs.Features.CardFrames[kind]
}

// resizeCard follows a press on the card's edges; dx and dy are the
// pointer's travel in the window since the last frame.
func (a *app) resizeCard(edges uint8, dx, dy float32) {
	r := &a.ov.resize
	if r.edges == 0 {
		*r = cardResize{edges: edges, from: a.ov.frame, w: a.ov.w, h: a.ov.h}
		if a.overlayNative() {
			r.start = overlayCursor()
		}
	}
	moveX, moveY := int(r.dx+dx), int(r.dy+dy)
	r.dx, r.dy = r.dx+dx, r.dy+dy
	if a.overlayNative() {
		p := overlayCursor()
		moveX, moveY = p.X-r.start.X, p.Y-r.start.Y
	}
	w, h := r.w, r.h
	switch {
	case edges&cardEdgeLeft != 0:
		w -= moveX
	case edges&cardEdgeRight != 0:
		w += moveX
	}
	switch {
	case edges&cardEdgeTop != 0:
		h -= moveY
	case edges&cardEdgeBottom != 0:
		h += moveY
	}
	r.frame = settings.CardFrame{W: max(w, layout.AnswerW), H: max(h, layout.CardChrome+cardResizeBodyMin)}
	a.overlaySync()
}

// endCardResize saves the card's new size and place when the press lets go.
func (a *app) endCardResize() {
	r := a.ov.resize
	if r.edges == 0 {
		return
	}
	a.ov.resize = cardResize{}
	a.overlayDraggedAt(a.ov.frame)
	if card := a.ov.projection.view.Card; card != nil {
		frame := settings.CardFrame{W: a.ov.w, H: a.ov.h}
		a.updateSettings(func(s *settings.Settings) {
			if s.Features.CardFrames == nil {
				s.Features.CardFrames = map[string]settings.CardFrame{}
			}
			s.Features.CardFrames[card.Kind] = frame
		})
	}
	a.overlaySync()
}

// resizedFrame keeps the edges a resize does not hold where they were
// when it began.
func (r cardResize) resizedFrame(frame mygo.Rectangle) mygo.Rectangle {
	frame.X, frame.Y = r.from.X, r.from.Y
	if r.edges&cardEdgeLeft != 0 {
		frame.X = r.from.X + r.from.Width - frame.Width
	}
	if r.edges&cardEdgeTop != 0 {
		frame.Y = r.from.Y + r.from.Height - frame.Height
	}
	return frame
}
