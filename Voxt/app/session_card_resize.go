package main

// The session window as a card (card.go): the answer card, or the recording
// bar with its live text in lines.

import (
	"github.com/egoist/mygo"
	"github.com/sgl-project/sglang-omni/Voxt/internal/overlay/layout"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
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

// Keep one width for the cards joined by the session row. Heights
// remain independent so short drafts stay compact and approvals fit.
func (a *app) sessionWidth(area mygo.Rectangle) int {
	f := a.prefs.Features
	key := string(store.KindRewrite)
	w := f.CardFrames[key].W
	if _, picked := f.CardSizes[key]; !picked && w == 0 {
		w = f.CardFrames["task"].W
	}
	if w == 0 {
		w = layout.CardSizes[f.CardSize(key)].Width(area, a.prefs.Overlay.Margin)
	}
	// Older task widths can be narrower than the answer card.
	return min(max(w, layout.AnswerW), layout.CardFillW(area, a.prefs.Overlay.Margin))
}

// A saved minimum is a resize limit, not permission to clip the face
// when moving to a smaller display. Shadows may extend past the edge.
func fitSessionFace(w, h int, area mygo.Rectangle) (int, int) {
	if area.Width > 0 && area.Height > 0 {
		return min(w, area.Width), min(h, area.Height)
	}
	return w, h
}

// New result cards inherit the session width. Keep explicit Translate
// and Transcribe sizes selected in Settings.
func (a *app) inheritSessionWidth(input *sessionCardProjectionInput, kind string) {
	if _, picked := a.prefs.Features.CardSizes[kind]; len(input.Sessions) > 0 && !picked && input.Frame.W == 0 {
		input.Frame.W = a.sessionWidth(a.ov.area)
	}
}
