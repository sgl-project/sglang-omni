package main

import (
	"testing"

	"github.com/egoist/mygo/ui"
)

// resetSteps chooses an item of Reset…, then clicks the buttons after it.
func resetSteps(item string, after ...string) []historyDemoStep {
	return append([]historyDemoStep{{label: "Reset Voxt…"}, {label: item, menu: true}}, historySteps(after...)...)
}

func settingsDemoStorageCases() []settingsDemoCase {
	return []settingsDemoCase{
		{name: "open data folder", fixture: "en/settings-storage-normal", steps: historySteps("Data folder", "Open Data folder"), want: []string{"openStorageFolder " + settingsFixtureHome + "/data"}},
		{name: "open model folder", fixture: "en/settings-storage-normal", scroll: "Model library", steps: historySteps("Model library", "Open Model library"), want: []string{"openStorageFolder " + settingsFixtureHome + "/models"}},
		{name: "choose data folder", fixture: "en/settings-storage-normal", steps: historySteps("Data folder", "Move…"), want: []string{"chooseStorageDataFolder"}},
		{name: "choose model folder", fixture: "en/settings-storage-normal", scroll: "Model library", steps: historySteps("Model library", "Change…"), want: []string{"chooseStorageModelFolder"}},
		{name: "storage history settings", fixture: "en/settings-storage-normal", steps: historySteps("Recordings"), want: []string{"showHistorySettings"}},
		{name: "remove previous data", fixture: "en/settings-storage-normal", steps: historySteps("Remove it"), want: []string{"removePrevious"}},
		{name: "dismiss move failure", fixture: "en/settings-storage-move-error", steps: historySteps("Dismiss"), want: []string{"dismissMoveFailure"}},
		{name: "cancel data move", fixture: "en/settings-storage-data-move-progress", steps: historySteps("Cancel"), want: []string{"cancelStorageDataMove"}},
		{name: "cancel model move", fixture: "en/settings-storage-model-move-progress", steps: historySteps("Cancel"), want: []string{"cancelStorageModelMove"}},
		{name: "model backup", fixture: "en/settings-storage-normal", scroll: "Back up models with Time Machine", steps: historySteps("Back up models with Time Machine"), want: []string{"setStorageModelBackup false"}},
		{name: "reset look", fixture: "en/settings-storage-normal", scroll: "Reset Voxt", steps: resetSteps("The look"), want: []string{"resetLook"}},
		{name: "reset settings", fixture: "en/settings-storage-normal", scroll: "Reset Voxt", steps: resetSteps("All settings…", "Reset settings"), want: []string{"resetSettings"}, check: func(t *testing.T, host *meetingDemoHost) {
			if host.settingsStorageUI.resetAsk != "" {
				t.Fatal("reset confirmation stayed open")
			}
		}},
		{name: "reset settings cancel", fixture: "en/settings-storage-normal", scroll: "Reset Voxt", steps: resetSteps("All settings…", "Cancel"), check: func(t *testing.T, host *meetingDemoHost) {
			if host.settingsStorageUI.resetAsk != "" {
				t.Fatal("reset confirmation stayed open")
			}
		}},
		{name: "erase everything", fixture: "en/settings-storage-erase-confirmation", steps: historySteps("Erase and restart"), want: []string{"eraseAll"}, check: func(t *testing.T, host *meetingDemoHost) {
			if host.settingsStorageUI.resetAsk != "" || host.settingsStorageUI.resetText != "" {
				t.Fatal("erase completion kept confirmation state")
			}
		}},
		{name: "ask erase", fixture: "en/settings-storage-normal", scroll: "Reset Voxt", steps: resetSteps("Everything…"), want: []string{"askErase"}, check: func(t *testing.T, host *meetingDemoHost) {
			if host.settingsStorageUI.resetAsk != "everything" || host.settingsStorageUI.resetText != "" {
				t.Fatal("erase confirmation did not open with empty text")
			}
		}},
		{name: "erase cancel", fixture: "en/settings-storage-normal", scroll: "Reset Voxt", steps: resetSteps("Everything…", "Cancel"), want: []string{"askErase"}, check: func(t *testing.T, host *meetingDemoHost) {
			if host.settingsStorageUI.resetAsk != "" {
				t.Fatal("erase confirmation stayed open")
			}
		}},
		{name: "report bug", fixture: "en/settings-about-normal", steps: historySteps("Report…"), want: []string{"openReport"}},
		{name: "meeting skip voice input", fixture: "en/meeting-settings-normal", scroll: "Skip personal voice input in summaries", steps: historySteps("Skip personal voice input in summaries"), want: []string{"setExcludeVoiceInputs true"}},
		{name: "meeting hide from sharing", fixture: "en/meeting-settings-normal", steps: historySteps("Hide from screen sharing"), want: []string{"setMeetingHideFromSharing false"}},
		{name: "report", fixture: "en/settings-about-normal", steps: historySteps("Report…"), want: []string{"openReport"}},
		{name: "prompt ignore", fixture: "en/shortcut-prompt-conflict", steps: historySteps("Ignore"), want: []string{"answerShortcutPrompt"}},
		{name: "prompt escape", fixture: "en/shortcut-prompt-conflict", steps: []historyDemoStep{{key: ui.KeyEscape}}, want: []string{"answerShortcutPrompt"}},
		{name: "prompt other settings", fixture: "en/shortcut-prompt-conflict", steps: historySteps("Open Fixture Other App settings"), want: []string{"openShortcutPromptLink fixture-other:///shortcuts"}},
		{name: "prompt change", fixture: "en/shortcut-prompt-conflict", steps: historySteps("Change shortcut"), want: []string{"changeShortcutPrompt /settings/shortcuts"}},
	}
}
