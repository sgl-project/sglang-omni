package main

// The opening (#4173): a few seconds of Voxt's mark at the first start of
// the app (before the setup guide) and of each major version; opening.go
// draws it.

import (
	"strings"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/pages/home"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

// openingTimeline is the opening's length as opening.go draws it. It plays
// in the length appearance.openingMillis gives, faster or slower along the
// same timeline.
const openingTimeline = 3200 * time.Millisecond

// openingLength is the length the opening plays in.
func (a *app) openingLength() time.Duration {
	if n := a.prefs.Appearance.OpeningMillis; n > 0 {
		return time.Duration(n) * time.Millisecond
	}
	return settings.DefaultOpeningMillis * time.Millisecond
}

// startOpening plays the opening at the first start of a major version,
// unless appearance.opening in the settings file is off. A window that waits
// hidden (opened at login into the menu bar) leaves it for a start that is
// seen.
func (a *app) startOpening(hidden bool) {
	major, _, _ := strings.Cut(a.version, ".")
	if hidden || !a.prefs.Appearance.Opening || a.prefs.Setup.OpeningSeen == major {
		return
	}
	a.updateSettings(func(s *settings.Settings) { s.Setup.OpeningSeen = major })
	a.openingStarted = time.Now()
}

// openingModel is the opening's view state this frame, nil once it has
// played or when the app's or the system's Reduce motion is on.
func (a *app) openingModel(systemReduceMotion bool) *openingViewState {
	if a.openingStarted.IsZero() {
		return nil
	}
	elapsed := time.Since(a.openingStarted)
	length := a.openingLength()
	if elapsed >= length || a.prefs.Appearance.ReduceMotion || systemReduceMotion {
		a.openingStarted = time.Time{}
		return nil
	}
	return &openingViewState{
		Elapsed: time.Duration(float64(elapsed) * float64(openingTimeline) / float64(length)),
		Outfit:  home.OutfitOn(a.now()),
	}
}
