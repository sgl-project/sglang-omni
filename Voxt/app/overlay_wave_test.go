package main

import (
	"testing"
	"time"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/overlay/layout"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
)

// TestWaveformGlides: the recording pill's thin line (it took the
// waveform's place) sways while nothing is heard yet, asking for a frame
// at every refresh, and asks for none without motion; a recording's levels reach the player with
// their count (the Ask card's waveform still draws them).
func TestWaveformGlides(t *testing.T) {
	a, _, _ := newTestApp(t)
	now := time.Now()
	a.prefs.Overlay.LiveLines = false
	recording := session.Snapshot{State: session.Recording, StartedAt: now}
	snap(a, recording)
	var animation sessionOverlayAnimation
	tt := hudTester(func(context *ui.Context) {
		a.refreshSessionOverlay(now)
		sessionOverlayView(context, &a.ov.projection.view, a.currentSessionOverlayLayout(), a,
			sessionOverlayLocal{Overlay: &a.ov.ui, Card: &a.answer.ui}, animation,
			a.postSessionOverlayMeasurements, func() { a.ov.reveal = false })
	}, a.ov.w+2*layout.Pad, a.ov.h+2*layout.Pad)
	tt.Frame()
	if tt.FramePending() {
		t.Error("the still line asked for a frame at every refresh")
	}
	animation = sessionOverlayAnimation{Motion: true, Phase: 1}
	tt.Frame()
	if !tt.FramePending() {
		t.Error("the moving line did not ask for the next refresh's frame")
	}
	bars := layout.WaveBars(wave())

	// The levels reach the player as they come: played out, it shows them.
	recording.Levels, recording.LevelCount = wave(), 400
	snap(a, recording)
	if got := a.wave.Bars(time.Now().Add(time.Second)); got != bars {
		t.Errorf("the player's bars %v, want the levels' %v", got, bars)
	}
	// Nothing moves here (no native overlay): the bars are the levels' own.
	if a.overlayWave() != nil {
		t.Error("gliding bars without motion")
	}
	// A snapshot set as it is, not through sessionChanged (the overlay's
	// check), shows its levels.
	a.ov.native = true
	a.sess = session.Snapshot{ID: "set", State: session.Recording, Levels: wave()}
	glides := a.overlayWave()
	if glides == nil {
		t.Fatal("a snapshot set as it is: no gliding bars")
	}
	if got := glides(time.Now()); got != bars {
		t.Errorf("a snapshot set as it is: %v, want the levels' %v", got, bars)
	}
}
