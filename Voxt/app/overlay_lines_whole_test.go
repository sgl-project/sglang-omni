package main

import (
	"strings"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/overlay/layout"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

// recordLines shows partial in the recording bar, as its view measures it.
func recordLines(t *testing.T, a *app, id, partial string) {
	t.Helper()
	a.measureHook = nil
	a.sess = session.Snapshot{ID: id, State: session.Recording, Partial: partial}
	a.overlaySync()
	tt := hudTester(a.overlayView, a.ov.w+2*layout.Pad, a.ov.h+2*layout.Pad)
	frames(tt)
	a.overlaySync()
	tt.SetSize(a.ov.w+2*layout.Pad, a.ov.h+2*layout.Pad)
	frames(tt)
}

// TestLiveLinesAreWhole: the live text's room is a whole number of its
// lines, at the default size and at one the user dragged to, so that no line
// is cut through at the top once the text scrolls.
func TestLiveLinesAreWhole(t *testing.T) {
	for _, words := range []string{strings.Repeat("and then the meeting moves to Thursday ", 60), strings.Repeat("会议改到星期四下午三点", 60)} {
		for _, frame := range []settings.CardFrame{{}, {W: 600, H: 217}} {
			a, _, _ := newTestApp(t)
			if frame.W > 0 {
				a.setCardFrame(recordingSizeKey, frame)
			}
			recordLines(t, a, "s1", strings.TrimSpace(words))
			scroll := a.ov.ui.lines.st
			if scroll.MaxY <= 0 || int(scroll.MaxY)%layout.LineH != 0 || scroll.MaxY != float32(int(scroll.MaxY)) {
				t.Errorf("size %v: the newest words are %v below the first, want whole lines of %d", frame, scroll.MaxY, layout.LineH)
			}
			if room := a.ov.h - layout.LinesHeight(0) + layout.LineH; room%layout.LineH != 0 || frame.H > 0 && a.ov.h > frame.H {
				t.Errorf("size %v: %d for the lines in a face %d high", frame, room, a.ov.h)
			}
		}
	}
}

// TestRecordingSizeIsTheMost: a height the user gave the bar is the most it
// grows to: a short recording leaves no empty room, and a drag of its width
// alone saves no height.
func TestRecordingSizeIsTheMost(t *testing.T) {
	a, _, _ := newTestApp(t)
	a.setCardFrame(recordingSizeKey, settings.CardFrame{W: 600, H: 400})
	recordLines(t, a, "s1", "Meet at three")
	if a.ov.w != 600 || a.ov.h != layout.LinesHeight(0) {
		t.Errorf("one line: %d by %d, want 600 by %d", a.ov.w, a.ov.h, layout.LinesHeight(0))
	}
	recordLines(t, a, "s2", strings.TrimSpace(strings.Repeat("and then the meeting moves to Thursday ", 100)))
	if a.ov.h <= 400-layout.LineH || a.ov.h > 400 {
		t.Errorf("many lines: %d high, want up to 400", a.ov.h)
	}
	recordLines(t, a, "s3", "Meet at three")
	a.resizeCard(cardEdgeRight, 50, 0)
	a.endCardResize()
	if got, want := a.settings.Get().Features.CardFrames[recordingSizeKey], (settings.CardFrame{W: 650, H: 400}); got != want {
		t.Errorf("saved %v after a drag of the width, want %v", got, want)
	}
}
