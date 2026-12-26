package main

import (
	"fmt"
	"testing"

	"github.com/egoist/mygo"
	"github.com/sgl-project/sglang-omni/Voxt/internal/meeting"
	"github.com/sgl-project/sglang-omni/Voxt/internal/overlay/layout"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

// TestMeetingCardResizes: a drag of the open card's edges resizes it, as the
// other cards; a higher one has more of the meeting's lines. The size and
// the place are kept, and a drag of the width leaves the height to the lines.
func TestMeetingCardResizes(t *testing.T) {
	a := recordingCard(t, meeting.ModeMeeting)
	a.meetSnap.Segments = nil
	for i := range 30 {
		a.meetSnap.Segments = append(a.meetSnap.Segments, meetingCardLine(fmt.Sprint(i), "s1", fmt.Sprintf("Line %d.", i)))
	}
	tt, m := meetingCardTester(t, a, false)
	from, _ := meetingCardFrame(m, mygo.Point{X: 1000, Y: 700}, ovTestArea)
	a.meetOvFrame = from
	y := float32(m.Height) / 2
	right := float32(m.Width - layout.Pad)
	tt.Press(right-1, y)
	tt.Move(right+59, y)
	tt.Frame()
	if a.meetOvModel.FaceW <= m.FaceW || a.meetOvModel.FaceH != m.FaceH {
		t.Fatalf("a drag of the right edge: %+v, from %+v", a.meetOvModel, m)
	}
	tt.Release(right+59, y)
	frames(tt)
	if got := a.prefs.Features.CardFrames[meetingSizeKey]; a.meetOvResize.edges != 0 || got.W <= m.FaceW || got.H != 0 {
		t.Fatalf("let go: saved %+v, held %b", got, a.meetOvResize.edges)
	}

	a.resizeMeetingCard(cardEdgeTop, 0, -200)
	a.endMeetingResize()
	saved := a.prefs.Features.CardFrames[meetingSizeKey]
	if saved.H != m.FaceH+200 {
		t.Fatalf("saved %+v after 200 more on %d", saved, m.FaceH)
	}
	tt, tall := meetingCardTester(t, a, false)
	if tall.FaceW != saved.W || tall.FaceH != saved.H || !tt.HasText("Line 22.") || !tt.HasText("Line 29.") {
		t.Errorf("the next card is %+v with %q, want %+v and more lines", tall, tt.Texts(), saved)
	}
	at := a.prefs.Features.Meeting.CardAt
	if at == nil || at.X != from.X+from.Width-layout.Pad || at.Y != from.Y+from.Height-layout.Pad {
		t.Errorf("placed at %+v, want the corner of %+v", at, from)
	}
	a.prefs.Features.Meeting.Collapsed = true
	if _, pill := meetingCardTester(t, a, false); pill.FaceW >= meetingCardW || pill.FaceH != meetingCardRowH {
		t.Errorf("the pill took the card's size: %+v", pill)
	}
}

// TestMeetingCardSizeKeepsItsBounds: a size saved on a larger display fits
// this one, and the least one has room for the row and a line.
func TestMeetingCardSizeKeepsItsBounds(t *testing.T) {
	a := recordingCard(t, meeting.ModeMeeting)
	a.setCardFrame(meetingSizeKey, settings.CardFrame{W: 5000, H: 5000})
	if got := a.meetingCardSize(ovTestArea); got.W > ovTestArea.Width || got.H > ovTestArea.Height {
		t.Errorf("%+v on %+v", got, ovTestArea)
	}
	a.setCardFrame(meetingSizeKey, settings.CardFrame{W: 10, H: 10})
	if got := a.meetingCardSize(ovTestArea); got.W != meetingCardW || got.H != meetingCardMinH {
		t.Errorf("the least size is %+v", got)
	}
}
