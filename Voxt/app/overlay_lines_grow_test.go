package main

import (
	"strings"
	"testing"

	"github.com/egoist/mygo"
	"github.com/sgl-project/sglang-omni/Voxt/internal/overlay/layout"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

// TestRecordingLinesGrowSmoothly: a new line makes the recording's bar grow
// over layout.CardGrow, as a card, its material with it and its far edge
// still; a rewritten end that is a line shorter takes nothing back.
func TestRecordingLinesGrowSmoothly(t *testing.T) {
	cursor := overlayCursor
	overlayCursor = func() mygo.Point { return mygo.Point{} }
	t.Cleanup(func() { overlayCursor = cursor })
	for _, position := range []string{"top", "bottom"} {
		a, _, _ := newTestApp(t)
		a.measureHook = nil // the view measures
		a.updateSettings(func(s *settings.Settings) { s.Overlay.Position = position })
		say := func(words int) {
			a.sess = session.Snapshot{ID: "s1", State: session.Recording, Partial: strings.TrimSpace(strings.Repeat("words ", words))}
			a.overlaySync()
		}
		say(8)
		tt := hudTester(a.overlayView, a.ov.w+2*layout.Pad, a.ov.h+2*layout.Pad)
		// What a drawing posts waits until it is over: native is only for it to move.
		var posted []func()
		a.postQueue = func(fn func()) { posted = append(posted, fn) }
		draw := func() {
			a.ov.native = true
			tt.Advance(frameTime)
			tt.SetSize(a.ov.w+2*layout.Pad, a.ov.h+2*layout.Pad) // draws
			a.ov.native = false
			for _, fn := range posted {
				fn()
			}
			posted = nil
		}
		draw()
		one := a.ov.h
		say(18)
		if a.ov.h != one {
			t.Errorf("%s: a guessed size makes the bar %d high, was %d", position, a.ov.h, one)
		}
		draw()
		two := a.ov.h
		if two <= one {
			t.Fatalf("%s: a line more: %d high, was %d", position, two, one)
		}
		draw()
		face := &a.ov.ui.face
		last := face.h
		if last > float32(one)+2 {
			t.Errorf("%s: the bar jumps from %d to %v", position, one, last)
		}
		steps := 0
		for ; face.h < float32(two) && steps < 60; steps++ {
			draw()
			if face.h < last || face.h > float32(two) {
				t.Fatalf("%s: %v after %v", position, face.h, last)
			}
			last = face.h
			style, rest := face.material(mygo.VibrancyStyle{}, a.ov.w, two), float64(float32(two)-face.h)
			if far, near := style.Bottom, style.Top; position == "top" && (far != rest || near != 0) || position == "bottom" && (near != rest || far != 0) {
				t.Fatalf("%s: the material leaves %v above and %v below of %v", position, near, far, rest)
			}
		}
		if steps < 5 || face.h != float32(two) {
			t.Errorf("%s: %v high after %d frames", position, face.h, steps)
		}
		say(9)
		draw()
		if a.ov.h != two {
			t.Errorf("%s: the rewritten end takes a line back: %d high", position, a.ov.h)
		}
	}
}
