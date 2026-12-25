package main

// The Rewrite card as a card (card.go). It is Rewrite's card, so it keeps
// Rewrite's size.

import (
	"github.com/egoist/mygo"
	"github.com/sgl-project/sglang-omni/Voxt/internal/overlay/layout"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// boxResizeMinH keeps the text box and its buttons on the card.
const boxResizeMinH = 320

type rewriteCardWindow struct{ *app }

func (c rewriteCardWindow) resizing() *cardResize { return &c.box.resize }
func (c rewriteCardWindow) face() (mygo.Rectangle, int, int) {
	w, h := c.boxFace()
	return c.boxFrame(), w, h
}
func (rewriteCardWindow) minFace() (int, int) { return layout.AnswerW, boxResizeMinH }
func (rewriteCardWindow) sizeKey() string     { return string(store.KindRewrite) }
func (c rewriteCardWindow) placed(window mygo.Rectangle) {
	c.keepVoicePlace(window, c.box.area, !c.voiceOpensDown(c.box.area), false)
}
func (c rewriteCardWindow) sync() { c.boxSync() }

func (a *app) resizeBox(edges uint8, dx, dy float32) {
	a.resizeCardBy(rewriteCardWindow{a}, edges, dx, dy)
}

func (a *app) endBoxResize() { a.endCardResizeOf(rewriteCardWindow{a}) }
