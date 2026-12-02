package main

import (
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/meeting"
	"github.com/sgl-project/sglang-omni/Voxt/internal/overlay/layout"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

// TestMeetingCardResizesFromItsEdges: the meeting card resizes from its
// edges as every card does (card.go), past the height its transcript
// would grow to, and keeps the size it was let go at.
func TestMeetingCardResizesFromItsEdges(t *testing.T) {
	a, _, _ := newTestApp(t)
	a.meetSnap = meeting.Snapshot{State: meeting.StateRecording}
	before := a.meetingOverlayModel().Layout
	a.resizeMeetingCard(cardEdgeRight|cardEdgeBottom, 60, 30)
	a.resizeMeetingCard(cardEdgeRight|cardEdgeBottom, 20, 400)
	resized := a.meetingOverlayModel().Layout
	if resized.Width != before.Width+80 || resized.Height != before.Height+430 || resized.Height <= meetingOvMaxFaceH+2*layout.Pad {
		t.Fatalf("dragged by 80x430: %+v, from %+v", resized, before)
	}
	a.endMeetingCardResize()
	if got := a.prefs.Features.CardFrames[meetingCardSize]; got.W != resized.Width-2*layout.Pad || got.H != resized.Height-2*layout.Pad {
		t.Errorf("saved %+v for a %+v card", got, resized)
	}
	if l := a.meetingOverlayModel().Layout; l != resized {
		t.Errorf("let go: %+v, dragged to %+v", l, resized)
	}
	a.requestMeetingFinish()
	a.resizeMeetingCard(cardEdgeRight|cardEdgeBottom, 20, 30)
	a.endMeetingCardResize()
	asked := a.meetingOverlayModel()
	if !asked.EndAsk || !asked.ShowExpanded {
		t.Fatalf("resizing hid the End question: %+v", asked)
	}
	a.keepMeetingRecording()
	if l := a.meetingOverlayModel().Layout; l.Width != resized.Width+20 || l.Height != resized.Height+30 {
		t.Errorf("End's bubble changed the saved face size: %+v, from %+v", l, resized)
	}
	a.resizeMeetingCard(cardEdgeLeft|cardEdgeTop, 5000, 5000)
	if l := a.meetingOverlayModel().Layout; l.Width != meetingOvWidths[0]+2*layout.Pad || l.Height != meetingOvChrome+cardResizeBodyMin+2*layout.Pad {
		t.Errorf("dragged past the smallest: %+v", l)
	}
}

// TestMeetingCardSavedSizeFitsTheScreen: a size saved on a larger display
// is no larger than this one's work area, so no edge is off the screen.
func TestMeetingCardSavedSizeFitsTheScreen(t *testing.T) {
	a, _, _ := newTestApp(t)
	a.meetSnap = meeting.Snapshot{State: meeting.StateRecording}
	a.setCardFrame(meetingCardSize, settings.CardFrame{W: 1800, H: 1100})
	l := a.meetingOverlayModel().Layout
	if l.Width-2*layout.Pad > layout.CardFillW(ovTestArea, a.prefs.Overlay.Margin) || l.Height > ovTestArea.Height {
		t.Errorf("a 1800x1100 size on a %dx%d work area: %+v", ovTestArea.Width, ovTestArea.Height, l)
	}
}
