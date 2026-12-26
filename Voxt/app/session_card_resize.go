package main

// The session window as a card (card.go): the answer card, or the recording
// bar with its live text in lines.

import (
	"github.com/egoist/mygo"
	"github.com/sgl-project/sglang-omni/Voxt/internal/overlay/layout"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

// recordingSizeKey is the recording bar's size in Features.CardFrames.
const recordingSizeKey = "recording"

type answerCardWindow struct{ *app }

func (c answerCardWindow) resizing() *cardResize { return &c.ov.resize }
func (c answerCardWindow) face() (mygo.Rectangle, int, int) {
	return c.ov.frame, c.ov.w, c.ov.h
}
func (c answerCardWindow) minFace() (int, int) {
	if c.sizeKey() == recordingSizeKey {
		return layout.LinesMinW, linesMinH
	}
	return layout.AnswerW, layout.CardChrome + cardResizeBodyMin
}
func (c answerCardWindow) sizeKey() string {
	if mode := c.ov.projection.view.Mode; mode == ovRecording || mode == ovWorking {
		return recordingSizeKey
	}
	if card := c.ov.projection.view.Card; card != nil {
		return card.Kind
	}
	return ""
}
func (c answerCardWindow) placed(window mygo.Rectangle) {
	c.keepVoicePlace(window, c.ov.area, !c.voiceOpensDown(c.ov.area), false)
}
func (c answerCardWindow) sync() { c.overlaySync() }

// cardFrame is the size the user gave kind's card: the one being dragged
// to, or the saved one.
func (a *app) cardFrame(kind string) settings.CardFrame {
	if a.ov.resize.edges != 0 && a.ov.resize.key == kind {
		return a.ov.resize.frame
	}
	return a.prefs.Features.CardFrames[kind]
}

func (a *app) resizeCard(edges uint8, dx, dy float32) {
	a.resizeCardBy(answerCardWindow{a}, edges, dx, dy)
}

func (a *app) endCardResize() { a.endCardResizeOf(answerCardWindow{a}) }
