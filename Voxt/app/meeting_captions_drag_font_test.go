package main

import (
	"encoding/json"
	"testing"

	"github.com/egoist/mygo"
	"github.com/sgl-project/sglang-omni/Voxt/internal/meeting"
	"github.com/sgl-project/sglang-omni/Voxt/internal/overlay/layout"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

// TestMeetingCaptionDragHandle: the row over the captions takes the pointer
// so the shared card drag handle can move the strip; its words still let clicks through.
func TestMeetingCaptionDragHandle(t *testing.T) {
	a := recordingCard(t, meeting.ModeCaptions)
	a.meetSnap.Presenting = true
	tt, model := meetingCardTester(t, a, true)
	top := float32(layout.Pad)
	left := float32(model.Width - layout.Pad - model.FaceW)
	if over, through := captionPointerAt(left+4, top+8, model, &a.meetOvUI); !over || through {
		t.Fatalf("the caption drag handle takes clicks = over %v, through %v; want over and not through", over, through)
	}
	text, ok := tt.Find("Listening…")
	if !ok {
		t.Fatal("the caption text is not drawn")
	}
	if over, through := captionPointerAt(text.X+text.W/2, text.Y+text.H/2, model, &a.meetOvUI); !over || !through {
		t.Fatalf("the caption words let clicks through = over %v, through %v", over, through)
	}
}

// TestMeetingCaptionDragKeepsNativeEvents: a pointer poll while the captions
// are dragged must not turn click-through back on under the mouse button.
func TestMeetingCaptionDragKeepsNativeEvents(t *testing.T) {
	a := recordingCard(t, meeting.ModeCaptions)
	a.meetSnap.Presenting = true
	tt, model := meetingCardTester(t, a, false)
	text, ok := tt.Find("Listening…")
	if !ok {
		t.Fatal("the caption text is not drawn")
	}
	frame := mygo.Rectangle{X: 100, Y: 100, Width: model.Width, Height: model.Height}
	a.meetOvFrame = frame
	a.meetOvWin = new(mygo.Window)
	a.meetOvUI.over = true // do not invalidate a zero-value native window in this test
	a.meetOvDragging = true
	a.meetOvThrough = true
	t.Cleanup(func() { a.meetOvWin = nil })

	previousCursor, previousDown := overlayCursor, overlayPointerDown
	overlayCursor = func() mygo.Point {
		return mygo.Point{X: 100 + int(text.X+text.W/2), Y: 100 + int(text.Y+text.H/2)}
	}
	down := true
	overlayPointerDown = func() bool { return down }
	t.Cleanup(func() { overlayCursor, overlayPointerDown = previousCursor, previousDown })
	var ignores []bool
	previousIgnore := meetingIgnoreMouseEvents
	meetingIgnoreMouseEvents = func(_ *mygo.Window, ignore bool) { ignores = append(ignores, ignore) }
	t.Cleanup(func() { meetingIgnoreMouseEvents = previousIgnore })

	a.captionPointer()
	if a.meetOvThrough || len(ignores) != 1 || ignores[0] {
		t.Fatalf("a drag poll made the captions transparent to mouse events: through=%v, ignores=%v", a.meetOvThrough, ignores)
	}
	down = false
	a.meetOvDragging = false
	a.captionPointer()
	if !a.meetOvThrough || len(ignores) != 2 || !ignores[1] {
		t.Fatalf("releasing the drag did not restore click-through on the caption words: through=%v, ignores=%v", a.meetOvThrough, ignores)
	}
	down = true
	a.captionPointer()
	if !a.meetOvThrough || len(ignores) != 2 {
		t.Fatalf("an ordinary caption click stopped passing through: through=%v, ignores=%v", a.meetOvThrough, ignores)
	}
}

// TestMeetingCaptionDragPositionIsItsOwn: a caption drag is saved apart from
// the card's position, which is left alone.
func TestMeetingCaptionDragPositionIsItsOwn(t *testing.T) {
	a := recordingCard(t, meeting.ModeCaptions)
	a.meetSnap.Presenting = true
	a.updateSettings(func(s *settings.Settings) {
		s.Features.Meeting.CardAt = &settings.CardPoint{X: 111, Y: 222}
	})
	a.syncMeetingOverlay()
	model := a.meetOvModel
	start := mygo.Rectangle{X: 100, Y: 100, Width: model.Width, Height: model.Height}
	moved := start
	moved.X, moved.Y = start.X-120, start.Y+30
	a.meetOvWin = new(mygo.Window)
	a.meetOvShown, a.meetOvFrame, a.meetOvPlaced = true, start, model
	t.Cleanup(func() { a.meetOvWin = nil })

	previousBounds, previousDown := overlayWindowBounds, overlayPointerDown
	overlayWindowBounds = func(draggedWindow, bool) mygo.Rectangle { return moved }
	overlayPointerDown = func() bool { return true }
	t.Cleanup(func() { overlayWindowBounds, overlayPointerDown = previousBounds, previousDown })

	a.meetingOverlayDragged()
	raw, err := json.Marshal(a.prefs.Features.Meeting)
	if err != nil {
		t.Fatal(err)
	}
	var stored struct {
		StripAt *settings.CardPoint `json:"stripAt"`
		CardAt  *settings.CardPoint `json:"cardAt"`
	}
	if err := json.Unmarshal(raw, &stored); err != nil {
		t.Fatal(err)
	}
	corner := meetingCardCorner(moved, model, false)
	if stored.StripAt == nil || *stored.StripAt != (settings.CardPoint{X: corner.X, Y: corner.Y}) {
		t.Fatalf("caption drag saved stripAt = %+v, want %+v", stored.StripAt, corner)
	}
	if stored.CardAt == nil || *stored.CardAt != (settings.CardPoint{X: 111, Y: 222}) {
		t.Fatalf("caption drag changed the card's CardAt to %+v", stored.CardAt)
	}
	a.setMeetingCaptionsTop(true)
	if a.prefs.Features.Meeting.StripAt != nil {
		t.Fatal("Move to the top left the manual position in charge")
	}
}

func TestMeetingOverlayProgrammaticMoveDoesNotOverwritePosition(t *testing.T) {
	a := recordingCard(t, meeting.ModeCaptions)
	a.meetSnap.Presenting = true
	a.updateSettings(func(s *settings.Settings) {
		s.Features.Meeting.CardAt = &settings.CardPoint{X: 333, Y: 444}
		s.Features.Meeting.StripAt = &settings.CardPoint{X: 333, Y: 444}
	})
	a.syncMeetingOverlay()
	a.meetOvView.Shape = meetingShapeChat
	a.meetOvView.AtEdge = true
	model := a.meetOvModel
	start := mygo.Rectangle{X: 100, Y: 100, Width: model.Width, Height: model.Height}
	moved := start
	moved.X, moved.Y = start.X+40, start.Y+20
	a.meetOvWin = new(mygo.Window)
	a.meetOvShown, a.meetOvFrame, a.meetOvPlaced = true, start, model
	a.win, a.ov.native = nil, false
	t.Cleanup(func() { a.meetOvWin = nil })

	previousBounds, previousDown := overlayWindowBounds, overlayPointerDown
	overlayWindowBounds = func(draggedWindow, bool) mygo.Rectangle { return moved }
	overlayPointerDown = func() bool { return false }
	t.Cleanup(func() { overlayWindowBounds, overlayPointerDown = previousBounds, previousDown })

	// A shutdown, edge snap, or layout move is not a user drag. It must not
	// replace the position the user last chose.
	a.meetingOverlayDragged()
	if got := a.prefs.Features.Meeting.CardAt; got == nil || *got != (settings.CardPoint{X: 333, Y: 444}) {
		t.Fatalf("a programmatic move overwrote CardAt to %+v", got)
	}

	// Releasing an actual drag still saves its final position.
	a.meetOvDragging = true
	a.meetingOverlayDragged()
	corner := meetingCardCorner(moved, model, false)
	want := settings.CardPoint{X: corner.X, Y: corner.Y}
	if got := a.prefs.Features.Meeting.CardAt; got == nil || *got != want {
		t.Fatalf("releasing a drag saved %+v, want %+v", got, want)
	}
}

// TestMeetingBodyTextFollowsAppearanceScale: both meeting styles use the
// Appearance text scale, with line heights and face heights growing with it.
func TestMeetingBodyTextFollowsAppearanceScale(t *testing.T) {
	for _, tc := range []struct {
		name  string
		strip bool
		text  string
		baseH float32
	}{
		{name: "card", text: "The fourth line.", baseH: meetingCardLineH},
		{name: "captions", strip: true, text: "Caption text", baseH: meetingCaptionSubH},
	} {
		for _, scale := range []float64{0.9, 1.25} {
			t.Run(tc.name+"/"+testScaleName(scale), func(t *testing.T) {
				a := recordingCard(t, meeting.ModeMeeting)
				if tc.strip {
					a = recordingCard(t, meeting.ModeCaptions)
					a.meetSnap.Presenting = true
					a.meetSnap.Captions = []meeting.Caption{{ID: "1", Text: tc.text, Translation: "Translated text"}}
				}
				a.updateSettings(func(s *settings.Settings) { s.Appearance.Scale = scale })
				tt, model := meetingCardTester(t, a, false)
				text, ok := tt.Find(tc.text)
				if !ok {
					t.Fatalf("the body text is not drawn: %q", tt.Texts())
				}
				if want := tc.baseH * float32(scale); text.H < want-0.01 || text.H > want+0.01 {
					t.Errorf("body line height at scale %.2f = %.2f, want %.2f", scale, text.H, want)
				}
				if tc.strip {
					translation, found := tt.Find("Translated text")
					want := meetingCaptionLineH * float32(scale)
					if !found || translation.H < want-0.01 || translation.H > want+0.01 {
						t.Errorf("translation line height at scale %.2f = %.2f, want %.2f", scale, translation.H, want)
					}
				}
				if model.FaceH <= meetingCardRowH {
					t.Errorf("the face did not grow its text room: %+v", model)
				}
			})
		}
	}
}

func testScaleName(scale float64) string {
	if scale == 0.9 {
		return "90"
	}
	return "125"
}

func TestAppearanceScaleResyncsMeetingOverlay(t *testing.T) {
	a := recordingCard(t, meeting.ModeMeeting)
	a.syncMeetingOverlay()
	a.meetOvShown = true // the native overlay the scale notification resyncs
	before := a.meetOvModel.FaceH
	previous := a.prefs
	current := previous
	current.Appearance.Scale = 1.25
	a.settingsChanged(previous, current)
	if a.meetOvModel.FaceH <= before {
		t.Fatalf("the open meeting overlay kept its old text size: face height %d, was %d", a.meetOvModel.FaceH, before)
	}
}
