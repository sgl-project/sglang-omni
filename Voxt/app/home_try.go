package main

// Where a try runs: a shortcut pressed while Voxt is in front starts a try
// on the share card or the setup guide's matching step. Everywhere else it
// starts a normal session, as in another app.

import (
	"os"

	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// ---- Try places ----

// tryPlace is where a shortcut pressed while Voxt is in front runs as a try.
type tryPlace int

const (
	placeNone       tryPlace = iota // not a try: a session as anywhere else
	placeIgnore                     // the setup guide waits for another feature's shortcut
	placeOnboarding                 // the setup guide's step
	placeShare                      // the share card (share_card.go): any feature's result fills it
)

// tryPlace decides where a shortcut of kind, pressed with target in
// front, runs: a try when target is Voxt and the setup guide's step or the
// share card shows, and no text field of the window has the focus: then a
// session types into that field, as in another app (FB10).
func (a *app) tryPlace(kind store.Kind, target proto.App) tryPlace {
	if target.PID == 0 || target.PID != os.Getpid() {
		return placeNone
	}
	if a.ob.open {
		if k, ok := obStepKind(a.ob.step); ok && k == kind {
			return placeOnboarding
		}
		return placeIgnore
	}
	if a.settingsOpen || a.textFocused() {
		return placeNone
	}
	// The card shows only on Home: off it, a card left open takes nothing.
	if a.share.open && a.share.studio == nil && a.router.Path() == "/home" {
		return placeShare
	}
	return placeNone
}

// tryStarted keeps a try a shortcut started (id, "" when it did not:
// then n says why) for the place that shows it.
func (a *app) tryStarted(place tryPlace, id string, n *sessionNotice) {
	switch place {
	case placeOnboarding:
		a.obTryStarted(id, n) // onboarding.go
	case placeShare:
		a.shareTryStarted(id, n) // share_controller.go
	}
}

// textFocused says whether the user types in a field of the main window
// (MyGo patch 0010).
func (a *app) textFocused() bool { return a.mainUI.TextFocused() }
