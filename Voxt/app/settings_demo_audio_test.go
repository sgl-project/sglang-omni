package main

import "github.com/egoist/mygo/ui"

func settingsDemoAudioCases() []settingsDemoCase {
	return []settingsDemoCase{
		{name: "refresh microphones", fixture: "en/settings-audio-normal", steps: historySteps("Order of preference", "Refresh microphones"), want: []string{"loadDevices"}},
		{name: "restart helper", fixture: "en/settings-audio-no-helper", steps: historySteps("Restart helper"), want: []string{"restartHelper"}},
		{name: "add microphone", fixture: "en/settings-audio-normal", steps: historySteps("Order of preference", "Add Fixture Other Microphone"), want: []string{"addDevice fixture-mic-other"}},
		{name: "move microphones", fixture: "en/settings-audio-normal", steps: historySteps("Order of preference", "Move Fixture Primary Microphone down", "Move Fixture Secondary Microphone up"), want: []string{
			"moveDevice fixture-mic-primary 1", "moveDevice fixture-mic-secondary -1",
		}},
		{name: "remove microphones", fixture: "en/settings-audio-normal", steps: historySteps("Order of preference", "Remove Fixture Primary Microphone", "Remove Fixture Secondary Microphone"), want: []string{
			"removeDevice fixture-mic-primary", "removeDevice fixture-mic-secondary",
		}},
		{name: "longest recording", fixture: "en/settings-audio-normal", scroll: "Longest recording", steps: settingsDemoSelect("Longest recording", ui.KeyDown), want: []string{"setMaxMinutes 60"}},
		{name: "mute output", fixture: "en/settings-audio-normal", scroll: "Mute other audio while recording", steps: historySteps("Mute other audio while recording"), want: []string{"setMuteOutput false"}},
		{name: "sounds off", fixture: "en/settings-audio-normal", scroll: "Volume", steps: historySteps("Start and stop sounds"), want: []string{"chooseSoundSource none"}},
		{name: "sounds on", fixture: "en/settings-audio-source-none", steps: historySteps("Start and stop sounds"), want: []string{"chooseSoundSource built-in"}},
		{name: "choose sound pair", fixture: "en/settings-audio-normal", scroll: "Volume", steps: []historyDemoStep{{label: "Sound"}, {label: "Beep", click: true}}, want: []string{"chooseSoundPair tally wrap"}},
		{name: "preview sound pair", fixture: "en/settings-audio-normal", scroll: "Volume", steps: historySteps("Play Soft"), want: []string{"previewSoundPair pebble nib"}},
		{name: "sound volume", fixture: "en/settings-audio-normal", scroll: "Volume", steps: historySteps("Loud"), want: []string{"setSoundVolume 100"}},
	}
}
