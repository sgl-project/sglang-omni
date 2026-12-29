package main

// What is still an experiment: Ask's sessions.

import (
	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
)

type settingsExperimentalLocalUI struct {
	sessionsOn bool
	gazeOn     bool
}

// labSessions are the rows of Ask's Sessions, in Experiments.
func labSessions(c *ui.Context, state settingsExperimentalViewState, actions settingsExperimentalActions, local *settingsExperimentalLocalUI) {
	title := i18n.T("Sessions")
	settingRowNoteTip(c, "ex-sessions", title, i18n.Platform("Each session keeps its own card and conversation. The session row on the card, the Rewrite card included, switches sessions, adds one with +, deletes the current one with × and renames one on a double-click; the menu bar lists them too. Keep a history, in History and storage, keeps sessions and their titles after a restart.", "Each session keeps its own card and conversation. The session row on the card, the Rewrite card included, switches sessions, adds one with +, deletes the current one with × and renames one on a double-click; the tray lists them too. Keep a history, in History and storage, keeps sessions and their titles after a restart."), i18n.Platform("Keep each card’s conversation in the menu bar and Dock", "Keep each card’s conversation in the tray and taskbar"), func() {
		if toggle(c.Key("ex-sessions-switch"), &local.sessionsOn).Label(title).Changed() {
			actions.setSessionsOn(local.sessionsOn)
		}
	})
	if state.SessionsUnsaved {
		groupBlock(c, func() {
			notice(c, "ex-sessions-unsaved", noticeWarn,
				i18n.T("History is off, so sessions end when Voxt quits. Turn on Keep a history in History and storage to keep them."),
				"", func() {
					if ui.Button(c.Key("ex-open-privacy"), i18n.T("Open History and storage")).Clicked() {
						actions.navigate("/settings/storage")
					}
				}, nil)
		})
	}
}

// sgliveSettings lists what macOS must allow the app that runs the SGLive
// gateway, or Voxt if the gateway leaves the screen to it. Only a connection tells which.
func sgliveSettings(c *ui.Context, state sgliveSettingsViewState, actions settingsExperimentalActions) {
	settingGroup(c, "SGLive", func() {
		settingRowTip(c, "ex-sglive-screen", i18n.T("Screen Recording"), i18n.T("To take pictures of the screen."), func() {
			permissionBadge(c, state.ScreenRecording)
			permissionOpen(c, "ex-sglive-screen-open", state.ScreenRecording, actions)
		})
		settingRowTip(c, "ex-sglive-access", i18n.T("Accessibility"), i18n.T("To read what is on the screen, click and type."), func() {
			permissionBadge(c, state.Accessibility)
			permissionOpen(c, "ex-sglive-access-open", state.Accessibility, actions)
		})
	})
	caption(c, i18n.T("Usually the SGLive gateway reads and controls the screen, and the app that started it, such as Terminal, needs these permissions. If the gateway leaves the screen to Voxt, Voxt needs them. A gateway that only uses its own browser needs neither."))
}
