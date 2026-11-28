package main

// Every card (the answer card, the Rewrite card, the meeting card) is a
// floating window around a face. What cards share works on a floatingCard, so a
// card gets it by being one: resizing from the edges and corners (wall
// 145), the edges a press holds following the pointer, the others staying
// where they are, and the size saved for the card when it lets go.

import (
	"math"

	"github.com/egoist/mygo"
	"github.com/sgl-project/sglang-omni/Voxt/internal/overlay/layout"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

// floatingCard is one kind of card, as the shared behaviour needs it.
type floatingCard interface {
	resizing() *cardResize                   // the resize in progress
	face() (window mygo.Rectangle, w, h int) // the window now, and its face's size
	minFace() (w, h int)                     // the smallest face a resize leaves
	sizeKey() string                         // its size's key in Features.CardFrames; "" saves none
	placed(window mygo.Rectangle)            // keeps the card where the resize left it
	sync()                                   // puts the window where the state says
}

// The card's edges a resize handle holds.
const (
	cardEdgeLeft uint8 = 1 << iota
	cardEdgeRight
	cardEdgeTop
	cardEdgeBottom
)

// cardResizeBodyMin is the least text a resized card keeps.
const cardResizeBodyMin = 40

// cardResize is a resize of a card in progress.
type cardResize struct {
	edges  uint8
	from   mygo.Rectangle // the window when the press began
	w, h   int            // the face then
	start  mygo.Point     // the pointer on the screen then
	dx, dy float32        // the pointer's travel, where there is no screen (tests)
	frame  settings.CardFrame
}

// overlayCursor is the pointer on the screen. The window moves under the
// pointer as a left or top edge follows it, so the travel is measured on
// the screen, not in the window.
var overlayCursor = func() mygo.Point { return mygo.Screen.CursorScreenPoint() }

// resizeCardBy follows a press on c's edges; dx and dy are the pointer's
// travel in the window since the last frame.
func (a *app) resizeCardBy(c floatingCard, edges uint8, dx, dy float32) {
	native, r := a.overlayNative(), c.resizing()
	if r.edges == 0 {
		window, w, h := c.face()
		*r = cardResize{edges: edges, from: window, w: w, h: h}
		if native {
			r.start = overlayCursor()
		}
	}
	moveX, moveY := int(r.dx+dx), int(r.dy+dy)
	r.dx, r.dy = r.dx+dx, r.dy+dy
	if native {
		p := overlayCursor()
		moveX, moveY = p.X-r.start.X, p.Y-r.start.Y
	}
	w, h := r.w, r.h
	switch {
	case r.edges&cardEdgeLeft != 0:
		w -= moveX
	case r.edges&cardEdgeRight != 0:
		w += moveX
	}
	switch {
	case r.edges&cardEdgeTop != 0:
		h -= moveY
	case r.edges&cardEdgeBottom != 0:
		h += moveY
	}
	minW, minH := c.minFace()
	r.frame = settings.CardFrame{W: max(w, minW), H: max(h, minH)}
	c.sync()
}

// endCardResizeOf saves c's new size and place when the press lets go.
func (a *app) endCardResizeOf(c floatingCard) {
	r := c.resizing()
	if r.edges == 0 {
		return
	}
	window, w, h := c.face()
	*r = cardResize{}
	if key := c.sizeKey(); key != "" {
		a.setCardFrame(key, settings.CardFrame{W: w, H: h})
	}
	c.placed(window)
	c.sync()
}

// setCardFrame saves frame as the size of key's cards.
func (a *app) setCardFrame(key string, frame settings.CardFrame) {
	a.updateSettings(func(s *settings.Settings) {
		if s.Features.CardFrames == nil {
			s.Features.CardFrames = map[string]settings.CardFrame{}
		}
		s.Features.CardFrames[key] = frame
	})
}

// fitFace is a saved face size kept to what the card allows on the work
// area: at least its least size (a smaller card shares Rewrite's size), at
// most the fill width and the area's height (a size saved on a larger
// display). An unknown area bounds only the least size.
func fitFace(frame settings.CardFrame, minW, minH int, area mygo.Rectangle, margin float64) (int, int) {
	w, h := max(frame.W, minW), max(frame.H, minH)
	if area.Width > 0 && area.Height > 0 {
		w = min(w, layout.CardFillW(area, margin))
		h = min(h, max(area.Height-int(math.Round(margin))-layout.Pad, minH))
	}
	return w, h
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
