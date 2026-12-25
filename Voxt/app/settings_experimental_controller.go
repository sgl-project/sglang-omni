package main

import (
	"github.com/sgl-project/sglang-omni/Voxt/internal/hotkey"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

func (a *app) experimentalSettingsModel() settingsExperimentalViewState {
	state := buildSettingsExperimentalViewState(i18n.CurrentTranslator(), settingsExperimentalStateInput{
		SGLive: a.tasks.sglive, Features: a.prefs.Features, HelperRecordsKeys: a.helperRecordsKeys(), KeepHistory: a.prefs.Privacy.KeepHistory,
		Tuning: a.prefs.Tuning, ANEStatus: a.modelStatus, ANEWarm: a.warm, ANEBin: a.aneBinFound(),
		ANESpeakers: a.aneSpeakersLoaded(), MeetingActive: a.meetSnap.State.Active(),
	})
	state.TasksBusy = state.TasksOn && a.tasksBusy()
	return state
}

// setTuning stores one tuning row (Settings → Experimental).
func (a *app) setTuning(key string, value float64, on bool, choice string) {
	a.updateSettings(func(s *settings.Settings) { setTuningField(&s.Tuning, key, value, on, choice) })
}

// resetTuning puts every tuning row back to Voxt's value.
func (a *app) resetTuning() {
	a.updateSettings(func(s *settings.Settings) { s.Tuning = settings.Tuning{} })
}

// setSessionKeys saves a session slot's shortcut (Settings → Experimental's
// Sessions); the settings' change re-syncs the shortcuts.
func (a *app) setSessionKeys(slot int, keys string) {
	if slot < 0 || slot >= len(hotkey.Sessions) {
		return
	}
	a.updateSettings(func(s *settings.Settings) {
		s.Features.Sessions[slot] = settings.Hotkey{Keys: keys, Trigger: settings.TriggerTap}
	})
}

// setSessionsOn turns sessions on or off. Off goes back to the first
// session and takes the session row off the cards; the other sessions'
// cards wait for on.
func (a *app) setSessionsOn(on bool) {
	a.updateSettings(func(s *settings.Settings) { s.Features.SessionsOn = on })
	if !on {
		a.switchSlot(a.sessions()[0].id)
		a.emptyCard = false
	}
	a.buildTrayMenu() // its session list comes and goes with the switch
	a.overlaySync()
}
