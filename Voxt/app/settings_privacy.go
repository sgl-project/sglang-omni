package main

// Settings → Privacy: what leaves this Mac (text, and a screenshot of the
// window or the copied image when the user turns that on, to the language
// model the user set up; the speech models run here; the network is also
// for update checks and model downloads), and what VoxtNew keeps here:
// the history, its recordings, the text in the logs.
// The history's own rows are in Settings → History and storage.

import (
	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
)

type settingsPrivacyLocalUI struct {
	keepHistory                bool
	keepAudio                  bool
	logText                    bool
	sendWindow                 bool
	sendClipboard              bool
	sendClipboardWithSelection bool
	clearHistoryAsk            bool
}

func privacySettings(c *ui.Context, state settingsPrivacyViewState, actions settingsPrivacyActions, local *settingsPrivacyLocalUI, historyLocal *historyAccessLocalUI) {
	settingGroup(c, i18n.T("Sent with a request"), func() {
		title := i18n.T("A screenshot of the window")
		settingRowNoteTip(c, "priv-window", title, i18n.T("When you start speaking, Voxt sends a screenshot of the window with the text, so the language model can spell names and terms as they appear on screen. Needs Screen Recording permission and a model that reads images."), i18n.T("To AI that reads pictures"), func() {
			if toggle(c.Key("priv-window"), &local.sendWindow).Label(title).Changed() {
				actions.setSendWindow(local.sendWindow)
			}
		})
		title = i18n.T("A picture you copied, with Rewrite")
		note := i18n.T("With text selected, only the text is sent")
		if local.sendClipboardWithSelection {
			note = i18n.T("Sent instead of the screenshot")
		}
		settingRowNoteTip(c, "priv-copied", title, i18n.T("With both on, the copied image goes, not the screenshot."), note, func() {
			if toggle(c.Key("priv-copied"), &local.sendClipboard).Label(title).Changed() {
				actions.setSendClipboardImage(local.sendClipboard)
			}
		})
	})
	settingGroup(c, i18n.T("Other programs"), func() { historyAccessSection(c, &state.HistoryAccess, actions, historyLocal) })
}

func historyStorageSettings(c *ui.Context, state settingsPrivacyViewState, actions settingsPrivacyActions, local *settingsPrivacyLocalUI) {
	settingGroup(c, i18n.T("History"), func() {
		help := i18n.T("When off, the menu bar and Dock menus do not list cards to reopen. Tasks are deleted, later ones when Voxt quits; the files they made stay.")
		if state.SessionsOn {
			help = i18n.T("When off, the menu bar and Dock menus do not list cards to reopen, and sessions end when Voxt quits. Clear history ends the other sessions too. Tasks are deleted, later ones when Voxt quits; the files they made stay.")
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
		settingRowTip(c, "priv-audio", title, i18n.T("Long dictations use a temporary file on this Mac even when Keep recordings is off. With history on, failed or cancelled recordings are still kept for 7 days so you can retry them."), func() {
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
