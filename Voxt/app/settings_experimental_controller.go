package main

import (
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

func (a *app) experimentalSettingsModel() settingsExperimentalViewState {
	state := buildSettingsExperimentalViewState(a.prefs.Features, a.prefs.Privacy.KeepHistory)
	state.GazeAvailable = sgliveShipped() && gazeAvailable()
	if a.tasks.sglive {
		state.SGLive = buildSGLiveSettingsViewState(i18n.CurrentTranslator())
	}
	return state
}

func (a *app) setSGLiveGaze(on bool) {
	a.updateSGLive(func(s *settings.SGLive) { s.Gaze = on })
}

// setSessionsOn turns sessions on or off. Off goes back to the first
// session and takes the session row off the cards; the other sessions'
// cards wait for on.
func (a *app) setSessionsOn(on bool) {
	a.updateSettings(func(s *settings.Settings) { s.Features.SessionsOn = on })
	if !on {
		a.switchSlot(a.sessions()[0].id, false)
		a.emptyCard = false
	}
	a.buildTrayMenu() // its session list comes and goes with the switch
	a.overlaySync()
}
