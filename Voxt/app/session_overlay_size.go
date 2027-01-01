package main

import (
	"fmt"

	"github.com/egoist/mygo"
	"github.com/sgl-project/sglang-omni/Voxt/internal/macx"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

func (a *app) overlaySize(_ overlayMode) (width, height int, exact bool) {
	return a.sessionOverlaySize(&a.ov.projection.view)
}

func (a *app) sessionOverlaySize(state *sessionOverlayViewState) (width, height int, exact bool) {
	previewCount := 0
	if state.Card != nil && state.Card.Conversation {
		previewCount = sessionCardBlockCount(state.Card)
	}
	a.trimBubblePreviews(previewCount)
	overlay := a.prefs.Overlay
	if a.measure == nil {
		a.measure = a.ovText
	}
	var previewCard *sessionCardViewState
	if (state.Mode == ovRecording || state.Mode == ovWorking) && state.Pill.Kind != "" {
		kind := state.Pill.Kind
		frame := a.cardFrame(recordingSizeKey)
		if !a.ov.resize.wide {
			frame.W = voiceWidth(a.prefs.Features, kind)
		}
		picked := ownSize(a.prefs.Features, kind)
		if picked {
			frame.H = 0 // a picked size keeps the preview as high as its text
		} else if a.ov.resize.wide && !a.ov.resize.high {
			frame.H = a.prefs.Features.CardFrames[recordingSizeKey].H // so does a drag of the width alone
		}
		if picked || frame.W > 0 {
			previewCard = &sessionCardViewState{Kind: kind, SizeStep: a.prefs.Features.CardSize(kind), Frame: frame}
		}
	}
	model := sessionOverlayLayoutFor(state, sessionOverlayLayoutInput{
		Measure:  a.measure,
		WorkArea: a.ov.area,
		Overlay: sessionOverlayLayoutStyle{
			Position: overlay.Position, Opacity: overlay.Opacity, Radius: overlay.Radius, Margin: overlay.Margin,
			ShowTime: overlay.ShowTime, LiveLines: overlay.LiveLines, HideLiveText: overlay.HideLiveText, Dark: overlay.Dark, Black: a.prefs.Appearance.Theme == settings.ThemeBlack,
			ReadingFont: settings.ResolveFont(a.prefs.Appearance.Font),
		},
		Memory: sessionOverlayLayoutMemory{
			LiveID: a.ov.live.id, LiveWidth: a.ov.live.w, LiveHeight: a.ov.live.h, LiveFaceW: a.ov.live.faceW, StreamHeight: a.ov.stream.h,
		},
		Measured:       a.ov.textW,
		PreviewHeights: a.sessionOverlayPreviewHeights(state),
		Reveal:         a.ov.reveal,
		Resizing:       (a.ov.resize.wide || a.ov.resize.high) && a.ov.resize.key == recordingSizeKey,
		StablePreview:  usesRecordingPreview(a.sess),
		PreviewCard:    previewCard,
	})
	a.ov.live = liveFace{id: model.LiveID, w: model.LiveWidth, h: model.LiveHeight, faceW: model.LiveFaceW}
	a.ov.stream.h = model.StreamHeight
	a.ov.layout = model
	return model.Width, model.Height, model.Exact
}

func faceRadius(overlay settings.Overlay, mode overlayMode, height int) float32 {
	radius := float32(overlay.Radius)
	if mode != ovAnswer {
		radius = min(radius, float32(height)/2)
	}
	return radius
}

func (a *app) ovTextWidth(key ovSized) (float32, bool) {
	measured, ok := a.ovText(key)
	return measured.w, ok
}

func (a *app) ovText(key ovSized) (ovMeasured, bool) {
	if a.measureHook != nil {
		width, height := a.measureHook(key)
		return ovMeasured{width, height}, true
	}
	if measured, ok := a.ov.textW[key]; ok {
		return measured, true
	}
	width, height := guessText(key)
	return ovMeasured{width, height}, false
}

func (a *app) postSessionOverlayMeasurements(measurements []sessionOverlayMeasurement) {
	if len(measurements) == 0 {
		return
	}
	a.post(func() {
		if a.ov.textW == nil || len(a.ov.textW) > 256 {
			a.ov.textW = map[ovSized]ovMeasured{}
		}
		changed := false
		for _, measurement := range measurements {
			measured := ovMeasured{measurement.Width, measurement.Height}
			if previous, ok := a.ov.textW[measurement.Key]; !ok || previous != measured {
				a.ov.textW[measurement.Key], changed = measured, true
			}
		}
		// A Markdown text reports its height on every paint
		// (overlay_card_markdown.go): only a new one resizes the face.
		if changed {
			a.overlayRestyle()
		}
	})
}

var ovTestArea = mygo.Rectangle{X: 0, Y: 25, Width: 1440, Height: 875}

var overlayFocusedWindowFrame = macx.FocusedWindowFrame
var overlayDisplayMatching = mygo.Screen.DisplayMatching
var overlayPointerDisplay = func() mygo.Display {
	return mygo.Screen.DisplayNearestPoint(mygo.Screen.CursorScreenPoint())
}

func (a *app) overlayArea() mygo.Rectangle {
	area, _ := a.overlayDisplay()
	return area
}

func (a *app) overlayDisplay() (mygo.Rectangle, string) {
	if !a.overlayNative() {
		return ovTestArea, "display=headless"
	}
	if frame, ok := overlayFocusedWindowFrame(); ok {
		display := overlayDisplayMatching(mygo.Rectangle(frame))
		return a.screenArea(display), fmt.Sprintf("display=%s[%d] area=%v source=focused window", display.Label, display.ID, display.WorkArea)
	}
	display := overlayPointerDisplay()
	return a.screenArea(display), fmt.Sprintf("display=%s[%d] area=%v source=pointer", display.Label, display.ID, display.WorkArea)
}

func (a *app) cardSize() (width, height int, exact bool) {
	return a.overlaySize(ovAnswer)
}
