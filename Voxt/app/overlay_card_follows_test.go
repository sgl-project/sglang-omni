package main

import (
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

// TestOverlayStaysForTheCard: with no place that is sure to take the text,
// the bar stays as it is until the card takes its place, rather than leaving
// for as long as the paste is checked.
func TestOverlayStaysForTheCard(t *testing.T) {
	a, _, _ := newTestApp(t)
	new(fakeTimers).install(a)
	a.updateSettings(func(s *settings.Settings) { s.Overlay.LiveLines = true })
	snap(a, session.Snapshot{ID: "s1", State: session.Recording, Partial: "meet at three"})
	moveVoice(a, -200, 100)
	frame := a.ov.frame
	for _, state := range []session.State{session.Recognizing, session.Composing, session.Delivering} {
		snap(a, session.Snapshot{ID: "s1", State: state, Partial: "meet at three", Result: "Meet at three."})
		if !a.ov.shown || a.ov.mode != ovWorking || a.ov.frame != frame {
			t.Errorf("%s: %s, shown %v, %+v; was %+v", state, a.ov.mode, a.ov.shown, a.ov.frame, frame)
		}
	}
	snap(a, session.Snapshot{ID: "s1", State: session.Done, Result: "Meet at three.", Card: true})
	if !a.ov.shown || a.ov.mode != ovAnswer || !sameBottom(a.ov.frame, frame) {
		t.Errorf("the card: %s, shown %v, %+v; the bar was at %+v", a.ov.mode, a.ov.shown, a.ov.frame, frame)
	}
}
