package main

import (
	"testing"

	"github.com/egoist/mygo/ui"
)

func settingsDemoKeyRecorderCases() []settingsDemoCase {
	return []settingsDemoCase{
		{name: "key button records", fixture: "en/key-recorder-set", steps: historySteps("Notes Right ⌘"), want: []string{"recordKeys note/0"}},
		{name: "key button hears the window's keys", fixture: "en/key-recorder-window", steps: []historyDemoStep{{mods: ui.Alt, key: ui.KeySpace}}, want: []string{`pressKeys "Option+Space" true`}},
		{name: "key button leaves the helper's keys", fixture: "en/key-recorder-helper", steps: []historyDemoStep{{mods: ui.Alt, key: ui.KeySpace}}},
		{name: "key button again", fixture: "en/key-recorder-refused", steps: historySteps("Notes Used by Transcribe"), want: []string{"stopKeys"}},
	}
}

func settingsDemoControlCases() []settingsDemoCase {
	return []settingsDemoCase{
		{name: "overlay position", fixture: "en/settings-appearance-normal", scroll: "Position", steps: historySteps("Top"), want: []string{"overlayEdited"}},
		{name: "overlay opacity", fixture: "en/settings-appearance-normal", scroll: "Opacity", steps: historySteps("60%"), want: []string{"overlayEdited"}},
		{name: "overlay live text", fixture: "en/settings-appearance-normal", scroll: "Words as you speak", steps: historySteps("Words as you speak"), want: []string{"overlayEdited"}},
		{name: "shortcut permissions", fixture: "en/settings-shortcuts-duplicate-problem-strict-fn-no-accessibility", steps: historySteps("Open Permissions"), want: []string{"openShortcutPermissions"}},
		{name: "shortcut preset", fixture: "en/settings-shortcuts-normal", steps: settingsDemoSelect("Shortcut set", ui.KeyDown), want: []string{"applyShortcutPreset fn"}},
		{name: "transcribe shortcut", fixture: "en/settings-shortcuts-normal", scroll: "Transcribe Right ⌥", steps: historySteps("Transcribe Right ⌥"), want: []string{"recordKeys transcribe/0"}},
		{name: "translate shortcut", fixture: "en/settings-shortcuts-normal", scroll: "Translate Right ⌥ ⇧", steps: historySteps("Translate Right ⌥ ⇧"), want: []string{"recordKeys translate/0"}},
		{name: "rewrite shortcut", fixture: "en/settings-shortcuts-normal", scroll: "Rewrite ⌃ Right ⌥", steps: historySteps("Rewrite ⌃ Right ⌥"), want: []string{"recordKeys rewrite/0"}},
		{name: "paste shortcut", fixture: "en/settings-shortcuts-normal", scroll: "Paste the last result ⌃⌥V", steps: historySteps("Paste the last result ⌃⌥V"), want: []string{"recordKeys paste-last/0"}},
		{name: "cancel shortcut", fixture: "en/settings-shortcuts-normal", scroll: "Cancel Esc", steps: historySteps("Cancel Esc"), want: []string{"recordKeys cancel/0"}},
		{name: "notes shortcut", fixture: "en/settings-shortcuts-normal", scroll: "Save a note Right ⌘", steps: historySteps("Save a note Right ⌘"), want: []string{"recordKeys note/0"}},
		{name: "sglive bar switch", fixture: "en/settings-sglive-off", steps: historySteps("Use SGLive"), want: []string{"setSGLiveOn true"}},
		{name: "sglive bar add a service", fixture: "en/settings-sglive-no-service", steps: historySteps("Add an AI service…"), want: []string{"navigate " + remotePath}},
		{name: "sglive bar model", fixture: "en/settings-sglive-no-model", steps: []historyDemoStep{{label: "Model"}, {label: "Anthropic · claude-opus-5-5", click: true}}, want: []string{`setSGLiveModel "anthropic claude-opus-5-5"`}},
		{name: "sglive bar check again", fixture: "en/settings-sglive-no-connection", steps: historySteps("Try again"), want: []string{"retryPictureCheck"}},
		{name: "sglive bar speech model", fixture: "en/settings-sglive-no-speech-model", steps: historySteps("Open Models"), want: []string{"navigate " + modelsPath}},
		{name: "sglive bar screen consent", fixture: "en/settings-sglive-consents", steps: historySteps("Allow: What SGLive sends to the model"), want: []string{"allowSGLiveScreen"}},
		{name: "sglive bar hearing consent", fixture: "en/settings-sglive-consents", steps: historySteps("Allow: What SGLive sends to the speech service"), want: []string{"allowSGLiveHearing"}},
		{name: "sglive bar shortcut", fixture: "en/settings-sglive-normal", scroll: "SGLive ⌃⌥S", steps: historySteps("SGLive ⌃⌥S"), want: []string{"recordKeys sglive/0"}},
		{name: "sglive bar approve all", fixture: "en/settings-sglive-normal", scroll: "Ask only about money and permanent deletion", steps: historySteps("Ask only about money and permanent deletion"), want: []string{"setSGLiveApproveAll true"}},
		{name: "sglive bar approve all off", fixture: "en/settings-sglive-approve-all", scroll: "Ask only about money and permanent deletion", steps: historySteps("Ask only about money and permanent deletion"), want: []string{"setSGLiveApproveAll false"}},
		{name: "sglive large bar", fixture: "en/settings-sglive-normal", scroll: "Larger floating bar", steps: historySteps("Larger floating bar"), want: []string{"setSGLiveLargeBar true"}},
		{name: "sglive bar polish", fixture: "en/settings-sglive-normal", scroll: "Polish what you say to SGLive", steps: historySteps("Polish what you say to SGLive"), want: []string{"setSGLivePolish true"}},
		{name: "sglive bar polish off", fixture: "en/settings-sglive-polish", scroll: "Polish what you say to SGLive", steps: historySteps("Polish what you say to SGLive"), want: []string{"setSGLivePolish false"}},
		{name: "sglive bar steps", fixture: "en/settings-sglive-normal", scroll: "Most steps in one task", steps: settingsDemoSelect("Most steps in one task", ui.KeyEnd), want: []string{"setSGLiveSteps 100"}},
		{name: "sglive bar open", fixture: "en/settings-sglive-normal", scroll: "Open SGLive", steps: historySteps("Open SGLive"), want: []string{"openSGLiveBar"}},
		{name: "sglive bar start again", fixture: "en/settings-sglive-failed", scroll: "Open SGLive", steps: historySteps("Open SGLive"), want: []string{"openSGLiveBar"}},
		{name: "sglive bar close", fixture: "en/settings-sglive-open", scroll: "Close SGLive", steps: historySteps("Close SGLive"), want: []string{"closeSGLive"}},
		{name: "send window", fixture: "en/settings-privacy-normal", steps: historySteps("A screenshot of the window"), want: []string{"setSendWindow false"}},
		{name: "send clipboard", fixture: "en/settings-privacy-normal", steps: historySteps("A picture you copied, with Rewrite"), want: []string{"setSendClipboardImage false"}},
		{name: "keep history", fixture: "en/settings-storage-normal", scroll: "Keep a history", steps: historySteps("Keep a history"), want: []string{"setKeepHistory false"}},
		{name: "keep audio", fixture: "en/settings-storage-normal", scroll: "Keep recordings", steps: historySteps("Keep recordings"), want: []string{"setKeepAudio false"}},
		{name: "privacy history settings", fixture: "en/settings-storage-normal", scroll: "Keep for", steps: settingsDemoSelect("Keep for", ui.KeyEnd), want: []string{"setHistoryKeep 7"}},
		{name: "clear history", fixture: "en/settings-storage-normal", scroll: "Clear history", steps: historySteps("Clear history…", "Delete history"), want: []string{"clearHistory"}, check: func(t *testing.T, host *meetingDemoHost) {
			if host.settingsForm.clearHistoryAsk {
				t.Fatal("clear confirmation stayed open")
			}
		}},
		{name: "clear history cancel", fixture: "en/settings-storage-normal", scroll: "Clear history", steps: historySteps("Clear history…", "Cancel"), check: func(t *testing.T, host *meetingDemoHost) {
			if host.settingsForm.clearHistoryAsk {
				t.Fatal("clear confirmation stayed open")
			}
		}},
		{name: "log text", fixture: "en/settings-about-normal", scroll: "Include what you said in the logs", steps: historySteps("Include what you said in the logs"), want: []string{"setLogText true"}},
		{name: "privacy access off", fixture: "en/settings-privacy-normal", scroll: "Allow reading", steps: historySteps("Allow reading"), want: []string{"setHistoryAccess false"}},
		{name: "privacy access on", fixture: "en/settings-privacy-offline-disabled", scroll: "Allow reading", steps: historySteps("Allow reading", "Turn on"), want: []string{"setHistoryAccess true"}, check: func(t *testing.T, host *meetingDemoHost) {
			if host.historyAccessUI.ask {
				t.Fatal("access confirmation stayed open")
			}
		}},
		{name: "privacy access cancel", fixture: "en/settings-privacy-offline-disabled", scroll: "Allow reading", steps: historySteps("Allow reading", "Cancel"), check: func(t *testing.T, host *meetingDemoHost) {
			if host.historyAccessUI.ask || host.historyAccessUI.historyAccess {
				t.Fatal("access cancellation changed local state")
			}
		}},
	}
}
