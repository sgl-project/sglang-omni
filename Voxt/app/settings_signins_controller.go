package main

import (
	"errors"
	"log/slog"
	"slices"

	"github.com/sgl-project/sglang-omni/Voxt/internal/harness"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
)

// loadSignIns reads the disk: never call it on the main thread.
func loadSignIns() []settingsSignInViewState {
	sites, err := harness.SavedSites()
	if err != nil {
		slog.Error("could not read the saved sign-ins", "err", err)
	}
	return buildSettingsSignIns(i18n.CurrentTranslator(), sites)
}

// forgetTaskSignIn removes a sign-in from this Mac.
func (a *app) forgetTaskSignIn(name string) {
	a.async(func() {
		err := harness.ForgetSite(name)
		a.post(func() {
			switch {
			case errors.Is(err, harness.ErrSiteBusy):
				a.toast(i18n.T("A task is using this sign-in. Stop the task, then try again."))
			case err != nil:
				slog.Error("could not forget a sign-in", "err", err)
				a.toast(i18n.T("Could not remove this sign-in: %s", err.Error()))
			default:
				a.computerSetup.SignIns = slices.DeleteFunc(slices.Clone(a.computerSetup.SignIns), func(s settingsSignInViewState) bool { return s.Name == name })
			}
		})
	})
}
