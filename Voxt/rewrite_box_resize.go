package main

// The Rewrite card resized from its edges and corners, as the answer card
// is (wall 145). It is Rewrite's card, so it keeps Rewrite's size.

import (
	"github.com/sgl-project/sglang-omni/Voxt/internal/overlay/layout"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// boxResizeMinH keeps the text box and its buttons on the card.
const boxResizeMinH = 320

// resizeBox follows a press on the card's edges; dx and dy are the
// pointer's travel in the window since the last frame.
func (a *app) resizeBox(edges uint8, dx, dy float32) {
	r := &a.box.resize
	if r.edges == 0 {
		w, h := a.boxFace()
		*r = startCardResize(edges, a.boxFrame(), w, h, a.overlayNative())
	}
	r.follow(a.overlayNative(), dx, dy, layout.AnswerW, boxResizeMinH)
	a.boxSync()
}

// endBoxResize saves the card's new size and place when the press lets go.
func (a *app) endBoxResize() {
	r := a.box.resize
	if r.edges == 0 {
		return
	}
	frame := a.boxFrame()
	a.box.resize = cardResize{}
	a.updateSettings(func(s *settings.Settings) {
		if s.Features.CardFrames == nil {
			s.Features.CardFrames = map[string]settings.CardFrame{}
		}
		s.Features.CardFrames[string(store.KindRewrite)] = r.frame
	})
	anchor := layout.Frame(a.box.area, a.prefs.Overlay, r.frame.W, r.frame.H)
	a.box.dragged.x, a.box.dragged.y = frame.X-anchor.X, frame.Y-anchor.Y
	a.ov.dragged = a.box.dragged
	a.saveCardDrag()
	a.boxSync()
}
