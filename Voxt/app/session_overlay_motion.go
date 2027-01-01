package main

import (
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/overlay/layout"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
)

// What moves in the overlay: the waveform and the phase of its glow.

func (a *app) overlayMotion() bool { return a.overlayNative() && !a.prefs.Appearance.ReduceMotion }

// overlayWave gives the waveform's bars at a time, gliding between the
// levels as they come (a.wave, fed in sessionChanged as they arrive), for
// the waveform's drawing to ask at every frame it paints; nil when nothing
// records or nothing moves, and the bars are the levels' own. It feeds the
// player too, which changes nothing for levels it has and shows a snapshot
// set without sessionChanged (the overlay's check) as it is.
func (a *app) overlayWave() func(time.Time) layout.Wave {
	if !a.overlayMotion() || a.sess.State != session.Recording {
		return nil
	}
	a.wave.Feed(a.sess.ID, a.sess.Levels, a.sess.LevelCount, time.Now())
	return a.wave.Bars
}

func (a *app) overlayPhase() float64 {
	if !a.overlayMotion() || a.ov.epoch.IsZero() {
		return 0
	}
	return time.Since(a.ov.epoch).Seconds()
}
