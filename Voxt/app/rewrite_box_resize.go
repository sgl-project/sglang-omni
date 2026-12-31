package main

// The Rewrite card as a card (card.go). It is Rewrite's card, so it keeps
// Rewrite's size. It is as high as its content (boxFitHeight) until the user
// drags its height.

import (
	"math"

	"github.com/egoist/mygo"
	"github.com/sgl-project/sglang-omni/Voxt/internal/overlay/layout"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

type rewriteCardWindow struct{ *app }

func (c rewriteCardWindow) resizing() *cardResize { return &c.box.resize }
func (c rewriteCardWindow) face() (mygo.Rectangle, int, int) {
	w, h := c.boxFace()
	return c.boxFrame(), w, h
}
func (c rewriteCardWindow) minFace() (int, int) {
	if c.sharedSessionFace() {
		return layout.AnswerW, c.sessionLeastHeight()
	}
	return layout.AnswerW, boxFaceMinH
}
func (rewriteCardWindow) sizeKey() string { return string(store.KindRewrite) }
func (c rewriteCardWindow) placed(window mygo.Rectangle) {
	c.keepVoicePlace(window, c.box.area, !c.voiceOpensDown(c.box.area), false)
}
func (c rewriteCardWindow) sync() { c.boxSync() }

func (a *app) resizeBox(edges uint8, dx, dy float32) {
	a.resizeCardBy(rewriteCardWindow{a}, edges, dx, dy)
}

func (a *app) endBoxResize() {
	if r := a.box.resize; r.edges&(cardEdgeTop|cardEdgeBottom) != 0 && a.sharedSessionFace() {
		// The cards joined by the session row have the task card's height.
		_, h := a.boxFace()
		a.saveCardFrame("task", settings.CardFrame{W: a.prefs.Features.CardFrames["task"].W, H: h}, false)
	}
	a.endCardResizeOf(rewriteCardWindow{a})
}

// boxResizeRoom is the most the card's height can be dragged to: what the
// card opens with again, and what the screen has from the edge that stays
// put. Let go, the card is as it was held.
func (a *app) boxResizeRoom() int {
	r, area := a.box.resize, a.box.area
	if area.Height <= 0 {
		return math.MaxInt
	}
	_, most := layout.FitFace(0, math.MaxInt, 0, 0, area, a.prefs.Overlay.Margin)
	if r.edges&cardEdgeTop != 0 {
		return min(most, r.from.Y+r.from.Height-area.Y-layout.Pad)
	}
	return min(most, cardUnits(area.Y+area.Height+layout.Pad-r.from.Y, a.prefs.Appearance.Scale)-2*layout.Pad)
}
