package main

import (
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/meeting"
	"github.com/sgl-project/sglang-omni/Voxt/internal/overlay/layout"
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
	a.resizeMeetingCard(cardEdgeLeft|cardEdgeTop, 5000, 5000)
	if l := a.meetingOverlayModel().Layout; l.Width != meetingOvWidths[0]+2*layout.Pad || l.Height != meetingOvChrome+cardResizeBodyMin+2*layout.Pad {
		t.Errorf("dragged past the smallest: %+v", l)
	}
}
