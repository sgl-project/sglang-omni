package main

// Settings → Privacy: what leaves this Mac (text to the language model the
// user set up; the speech models run here; the network is also for update
// checks and model downloads), and what VoxtNew keeps here: the history,
// its recordings, the text in the logs.
// The history's own rows are in Settings → History and storage.

import (
	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
)

type settingsPrivacyLocalUI struct {
	keepHistory     bool
	keepAudio       bool
	logText         bool
	clearHistoryAsk bool
}

func privacySettings(c *ui.Context, state settingsPrivacyViewState, actions settingsPrivacyActions, local *settingsPrivacyLocalUI, historyLocal *historyAccessLocalUI) {
	settingGroup(c, i18n.T("Voice filtering"), func() {
		t := c.Theme()
		enabled := state.PersonalVoice
		settingRowTip(c, "priv-personal-voice", i18n.T("Only transcribe my voice"), i18n.T("Check short clips on this device before Transcribe or Tasks processes them. Adds a short delay and can miss or mix up voices. Meeting audio stays unchanged. Turns off when you quit Voxt."), func() {
			if state.VoiceSetup {
				ui.Text(c, i18n.T("Checking voice sample…")).FontSize(px(t, fsCaption)).TextColor(t.TextMuted)
				return
			}
			if toggle(c.Key("priv-personal-voice-sw"), &enabled).Label(i18n.T("Only transcribe my voice")).Changed() {
				actions.setPersonalVoice(enabled)
			}
		})
	})
	settingGroup(c, i18n.T("Other programs"), func() { historyAccessSection(c, &state.HistoryAccess, actions, historyLocal) })
}

func historyStorageSettings(c *ui.Context, state settingsPrivacyViewState, actions settingsPrivacyActions, local *settingsPrivacyLocalUI) {
	settingGroup(c, i18n.T("History"), func() {
		help := i18n.Platform("When off, the menu bar and Dock menus do not list cards to reopen. Tasks are deleted, later ones when Voxt quits; the files they made stay.", "When off, the tray and taskbar menus do not list cards to reopen. Tasks are deleted, later ones when Voxt quits; the files they made stay.")
		if state.SessionsOn {
			help = i18n.Platform("When off, the menu bar and Dock menus do not list cards to reopen, and sessions end when Voxt quits. Clear history ends the other sessions too. Tasks are deleted, later ones when Voxt quits; the files they made stay.", "When off, the tray and taskbar menus do not list cards to reopen, and sessions end when Voxt quits. Clear history ends the other sessions too. Tasks are deleted, later ones when Voxt quits; the files they made stay.")
		}
		title := i18n.T("Keep a history")
		settingRowTip(c, "priv-history", title, help, func() {
			if toggle(c.Key("priv-history"), &local.keepHistory).Label(title).Changed() {
				actions.setKeepHistory(local.keepHistory)
			}
		})
		if !state.KeepAudioEnabled {
			return
		}
		title = i18n.T("Keep for")
		settingRow(c, "priv-keep-for", title, "", func() {
			selected := state.KeepFor
			if ui.Select(c.Key("priv-keep-for-select"), &selected, historyChoiceLabels(state.KeepForOptions)).Label(title).Width(px(c.Theme(), 140)).Changed() {
				actions.setHistoryKeep(historyChoiceValue(selected, state.KeepForOptions))
			}
		})
		title = i18n.T("Keep recordings")
		settingRowTip(c, "priv-audio", title, i18n.Platform("Long dictations use a temporary file on this Mac even when Keep recordings is off. With history on, failed or cancelled recordings are still kept for 7 days so you can retry them.", "Long dictations use a temporary file on this PC even when Keep recordings is off. With history on, failed or cancelled recordings are still kept for 7 days so you can retry them."), func() {
			if toggle(c.Key("priv-audio"), &local.keepAudio).Label(title).Changed() {
				actions.setKeepAudio(local.keepAudio)
			}
		})
	})
}

// clearHistoryRow asks before it deletes the history.
func clearHistoryRow(c *ui.Context, actions settingsPrivacyActions, local *settingsPrivacyLocalUI) {
	settingRow(c, "priv-clear", i18n.T("Clear history"), i18n.T("Every entry and its recording"), func() {
		if ui.Button(c.Key("priv-clear"), i18n.T("Clear history…")).TextColor(c.Theme().Danger).Clicked() {
			local.clearHistoryAsk = true
		}
	})
	clearHistoryDialog(c, actions, local)
}

func logsPreferences(c *ui.Context, actions settingsPrivacyActions, local *settingsPrivacyLocalUI) {
	title := i18n.T("Include what you said in the logs")
	settingRow(c, "priv-log-text", title, i18n.T("Only while you debug a problem"), func() {
		if toggle(c.Key("priv-log-text"), &local.logText).Label(title).Changed() {
			actions.setLogText(local.logText)
		}
	})
}

// clearHistoryDialog confirms Clear the history.
func clearHistoryDialog(c *ui.Context, actions settingsPrivacyActions, local *settingsPrivacyLocalUI) {
	t := c.Theme()
	modal(c.Key("priv-clear-ask"), &local.clearHistoryAsk, func() {
		ui.Text(c, i18n.T("Clear history?")).Bold()
		ui.Text(c, i18n.T("All transcriptions, translations and rewrites are deleted, with their recordings, and every task that is not at work; the files tasks made stay. This cannot be undone.")).Width(px(t, 380))
		ui.Row(c).Gap(px(t, sp2)).Justify(ui.End).Children(func() {
			if ui.Button(c.Key("priv-clear-cancel"), i18n.T("Cancel")).AutoFocus().Clicked() {
				local.clearHistoryAsk = false
			}
			if recordButton(c.Key("priv-clear-ok"), i18n.T("Delete history")).Clicked() {
				local.clearHistoryAsk = false
				actions.clearHistory()
			}
		})
	})
}
