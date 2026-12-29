package main

import (
	"context"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

func (a *app) privacySettingsModel(now time.Time) settingsPrivacyViewState {
	return buildSettingsPrivacyViewState(i18n.CurrentTranslator(), settingsPrivacyStateInput{
		PersonalVoice: a.personalVoice.Load() != nil, VoiceSetup: a.personalSetup,

		History: a.prefs.History,
		Privacy: a.prefs.Privacy, SessionsOn: a.prefs.Features.SessionsOn, ClearHistoryAsk: a.clearHistoryAsk,
		HistoryAccess: a.historyAccessModel(now),
	})
}

func (a *app) setKeepHistory(on bool) {
	a.updateSettings(func(current *settings.Settings) {
		current.Privacy.KeepHistory = on
		if !on {
			current.Privacy.KeepAudio = false
		}
	})
}

func (a *app) setKeepAudio(on bool) {
	a.updateSettings(func(current *settings.Settings) { current.Privacy.KeepAudio = on })
}

func (a *app) setLogText(on bool) {
	a.updateSettings(func(current *settings.Settings) { current.Privacy.LogText = on })
}

// clearHistory deletes every history entry and the tasks at rest, in the
// background.
func (a *app) clearHistory() {
	h := a.lib.store.History()
	tasks := a.forgetTasks() // tasks_forget.go
	kept := a.savingTasks()
	a.async(func() {
		kept() // before DeleteAll, which rewrites the database without what was deleted
		n, err := h.DeleteAll(context.Background(), "")
		a.post(func() {
			if n > 0 {
				a.historyChanged() // history_page.go
			}
			if err == nil {
				a.endSessions() // session_keep.go
			}
			if err != nil {
				a.toast(i18n.T("Could not clear the history: %v", err))
				return
			}
			n += tasks
			a.toast(i18n.N(n, "Deleted %d entry", "Deleted %d entries", n))
		})
	})
}
