package main

// The open meeting card as a card (card.go): its lines, or what stands for
// them before the first. A pill, the captions and a question have no size of
// their own to change.

import (
	"github.com/egoist/mygo"
	"github.com/sgl-project/sglang-omni/Voxt/internal/overlay/layout"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

const (
	// meetingSizeKey is the meeting card's size in Features.CardFrames.
	meetingSizeKey  = "meeting"
	meetingCardMinH = meetingCardRowH + 12 + cardResizeBodyMin
)

type meetingCardWindow struct{ *app }

func (c meetingCardWindow) resizing() *cardResize { return &c.meetOvResize }
func (c meetingCardWindow) face() (mygo.Rectangle, int, int) {
	return c.meetOvFrame, c.meetOvModel.FaceW, c.meetOvModel.FaceH
}
func (meetingCardWindow) minFace() (int, int) { return meetingCardW, meetingCardMinH }
func (c meetingCardWindow) sizeKey() string {
	if c.meetOvView.resizes() {
		return meetingSizeKey
	}
	return ""
}

func (c meetingCardWindow) placed(window mygo.Rectangle) {
	corner := mygo.Point{X: window.X + window.Width - layout.Pad, Y: window.Y + window.Height - layout.Pad}
	c.updateSettings(func(s *settings.Settings) {
		s.Features.Meeting.CardAt = &settings.CardPoint{X: corner.X, Y: corner.Y}
	})
}
func (c meetingCardWindow) sync() { c.syncMeetingOverlay() }

func (a *app) resizeMeetingCard(edges uint8, dx, dy float32) {
	a.resizeCardBy(meetingCardWindow{a}, edges, dx, dy)
}

func (a *app) endMeetingResize() { a.endCardResizeOf(meetingCardWindow{a}) }

// meetingCardSize is the open card's size on area: the one being dragged to,
// or the one the user left; 0 for as wide as it comes, as high as its lines.
func (a *app) meetingCardSize(area mygo.Rectangle) settings.CardFrame {
	frame := a.prefs.Features.CardFrames[meetingSizeKey]
	if a.meetOvResize.edges != 0 {
		frame = a.meetOvResize.frame
		if a.meetOvResize.edges&(cardEdgeTop|cardEdgeBottom) == 0 {
			frame.H = a.prefs.Features.CardFrames[meetingSizeKey].H
		}
	}
	w, h := layout.FitFace(frame.W, frame.H, meetingCardW, meetingCardMinH, area, a.prefs.Overlay.Margin)
	if frame.H == 0 {
		h = 0
	}
	return settings.CardFrame{W: w, H: h}
}
