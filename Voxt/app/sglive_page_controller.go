package main

import "github.com/sgl-project/sglang-omni/Voxt/internal/i18n"

const sglivePath = "/sglive"

func (a *app) sglivePageModel() sglivePageViewState {
	_, trouble := a.sgliveSetupNow()
	return buildSGLivePageViewState(i18n.CurrentTranslator(), a.sgliveSettingsModel(), sgliveBarNow(a), trouble)
}

// openSGLiveToSpeak is the page's button: like the shortcut, it turns the microphone on.
func (a *app) openSGLiveToSpeak() {
	if a.sgliveSettingsModel().CanOpen {
		sgliveBarOpen(a, true)
	}
}

// sgliveBadge is what the sidebar says about the bar.
func (a *app) sgliveBadge() string {
	if sgliveBarNow(a).Phase != sgliveOpen {
		return ""
	}
	return i18n.X("SGLive is open", "Open")
}

// leaveSGLivePage goes Home from the page of an SGLive that was turned off. The
// settings stay open: the switch is there.
func (a *app) leaveSGLivePage() {
	if a.router.Path() == sglivePath && a.pageHidden(sglivePath) {
		a.router.Replace("/home")
		a.syncNav()
		a.pageShown("/home")
	}
}
