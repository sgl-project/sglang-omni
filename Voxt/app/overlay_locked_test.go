package main

import (
	"slices"
	"strings"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/overlay/layout"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
)

// TestLiveLinesStayWhileWorking: from the stop to the result, the bar keeps
// the size and the words the recording showed last, and the place the user
// scrolled to. Words that come after the stop do not change it.
func TestLiveLinesStayWhileWorking(t *testing.T) {
	a, _, _ := newTestApp(t)
	words := strings.TrimSpace(strings.Repeat("and then the meeting moves to Thursday ", 40))
	a.sess = session.Snapshot{ID: "s1", State: session.Recording, Partial: words}
	a.overlaySync()
	frame := a.ov.frame
	if eight := layout.LiveH + 7*layout.LineH; a.ov.h != eight {
		t.Fatalf("a long recording is %d high, want eight lines (%d)", a.ov.h, eight)
	}
	tt := hudTester(a.overlayView, frame.Width, frame.Height)
	frames(tt)
	x, y := float32(a.ov.w/2+layout.Pad), float32(a.ov.h+layout.Pad-layout.LivePadY-20)
	tt.Move(x, y)
	tt.Scroll(x, y, 0, -60)
	frames(tt)
	read := a.ov.ui.lines.st.Y
	if end := a.ov.ui.lines.st.MaxY; read <= 0 || read >= end {
		t.Fatalf("the wheel did not scroll back to earlier lines: %v of %v", read, end)
	}

	for _, next := range []session.Snapshot{
		{ID: "s1", State: session.Recognizing, Partial: words},
		{ID: "s1", State: session.Recognizing, Partial: words + " and a late word"},
		{ID: "s1", State: session.Recognizing},
		{ID: "s1", State: session.Composing, Partial: "And then the meeting moves.", Draft: "And"},
	} {
		a.sess = next
		a.overlaySync()
		frames(tt)
		if a.ov.mode != ovWorking || a.ov.frame != frame {
			t.Errorf("%s: %s %+v, was %+v", next.State, a.ov.mode, a.ov.frame, frame)
		}
		pill := a.ov.projection.view.Pill
		if !slices.Contains(tt.Texts(), words) || !tt.HasText(pill.WorkingLabel) {
			t.Errorf("%s: %q does not show the words and %q", next.State, tt.Texts(), pill.WorkingLabel)
		}
		if got := a.ov.ui.lines.st.Y; got != read {
			t.Errorf("%s: scrolled from %v to %v", next.State, read, got)
		}
	}

	// Another session's words, and hidden ones, are not shown.
	a.sess = session.Snapshot{ID: "s2", State: session.Recognizing}
	a.overlaySync()
	if a.ov.h != layout.WorkH {
		t.Errorf("another session: %d high", a.ov.h)
	}
	a.prefs.Overlay.HideLiveText = true
	a.sess = session.Snapshot{ID: "s3", State: session.Recording, Partial: words}
	a.overlaySync()
	a.sess = session.Snapshot{ID: "s3", State: session.Recognizing, Partial: words}
	a.overlaySync()
	if a.ov.h != layout.WorkH || a.ov.projection.view.Pill.LockedText != "" {
		t.Errorf("hidden: %d high, %q", a.ov.h, a.ov.projection.view.Pill.LockedText)
	}
}
