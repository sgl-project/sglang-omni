package main

import (
	"strings"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/hotkey"
	"github.com/sgl-project/sglang-omni/Voxt/internal/overlay/layout"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// TestRecordingLinesResize: the recording's bar with its text in lines is
// resized from its edges as the cards are, its text takes the room, and the
// size stays while it works and for the next recording.
func TestRecordingLinesResize(t *testing.T) {
	a, _, _ := newTestApp(t)
	words := strings.TrimSpace(strings.Repeat("and then the meeting moves to Thursday ", 60))
	record := func(id string) {
		a.sess = session.Snapshot{ID: id, State: session.Recording, Partial: words}
		a.overlaySync()
	}
	record("s1")
	tt := hudTester(a.overlayView, a.ov.w+2*layout.Pad, a.ov.h+2*layout.Pad)
	frames(tt)
	w, h, from := a.ov.w, a.ov.h, a.ov.frame
	if w != 480+2*layout.LivePadX {
		t.Errorf("before a drag the bar is %d wide, want text 480 wide in it", w)
	}
	x, y := float32(layout.Pad+w-4), float32(layout.Pad+h-4)
	tt.Press(x, y)
	tt.Move(x+50, y+30)
	frames(tt)
	tt.Move(x+100, y+60)
	frames(tt)
	tt.Release(x+100, y+60)
	frames(tt)
	want := settings.CardFrame{W: w + 100, H: h + 60}
	if a.ov.w != want.W || a.ov.h != want.H || a.ov.frame.Y != from.Y {
		t.Fatalf("dragged 100 by 60: %+v, %d by %d, was %+v, %d by %d", a.ov.frame, a.ov.w, a.ov.h, from, w, h)
	}
	if got := a.settings.Get().Features.CardFrames; got[recordingSizeKey] != want || len(got) != 1 {
		t.Errorf("saved %v, want %v", got, want)
	}
	tt.SetSize(a.ov.w+2*layout.Pad, a.ov.h+2*layout.Pad)
	frames(tt)
	if line, ok := tt.Find(words); !ok || line.W < layout.LinesTextW+90 {
		t.Errorf("the text did not take the room: %+v", line)
	}

	a.sess = session.Snapshot{ID: "s1", State: session.Recognizing}
	a.overlaySync()
	if a.ov.w != want.W || a.ov.h != want.H {
		t.Errorf("while it works: %d by %d", a.ov.w, a.ov.h)
	}
	record("s2")
	if a.ov.w != want.W || a.ov.h != want.H {
		t.Errorf("the next recording: %d by %d", a.ov.w, a.ov.h)
	}
	a.resizeCard(cardEdgeRight|cardEdgeBottom, -5000, -5000)
	a.endCardResize()
	if a.ov.w != layout.LinesMinW || a.ov.h != linesMinH {
		t.Errorf("dragged small: %d by %d", a.ov.w, a.ov.h)
	}
}

// TestRecordingResizeCutShort: a recording that ends with its edge held
// gives the card after it neither the size nor the place.
func TestRecordingResizeCutShort(t *testing.T) {
	a, _, _ := newTestApp(t)
	a.sess = session.Snapshot{ID: "s1", State: session.Recording, Partial: "some words"}
	a.overlaySync()
	a.resizeCard(cardEdgeLeft, -200, 0)
	a.sess = session.Snapshot{}
	a.answer = answerCard{open: true, kind: store.KindRewrite, text: "An answer."}
	a.overlaySync()
	w := a.ov.w
	a.endCardResize()
	if a.ov.w != w || w != layout.CardSizes[a.prefs.Features.CardSize(hotkey.Rewrite)].W || len(a.settings.Get().Features.CardFrames) != 0 {
		t.Errorf("the card is %d wide, was %d; saved %v", a.ov.w, w, a.settings.Get().Features.CardFrames)
	}
}
