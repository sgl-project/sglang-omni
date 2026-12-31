package main

// Settings → Microphone and sound (/settings/audio): the microphones in the
// user's order of preference (settings.Audio.Devices: the first one connected
// records, else the system's default input), whether other audio is muted
// while recording (Audio.MuteOutput, mute_link.go), the longest recording, and
// the sounds a recording makes when it starts and stops (settings_sounds.go).
// The helper lists the inputs (capture.devices) when the section opens, when
// the helper becomes ready, after each session and with Refresh; the menu
// bar's Microphone submenu shows the last list (tray.go).

import (
	"slices"
	"strconv"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/icons"
)

type settingsAudioLocalUI struct {
	muteOutput        bool
	voiceprintEnabled bool
	orderOpen         bool // Order of preference shows its list
}

func audioSettings(c *ui.Context, state settingsAudioViewState, actions settingsAudioActions, local *settingsAudioLocalUI) {
	t := c.Theme()
	switch {
	case !state.HelperReady:
		pageNotice(c, "audio-no-helper", noticeWarn, i18n.T("Voxt can’t see your microphones"), i18n.T("Its helper is not running"), func() {
			if ui.Button(c.Key("audio-restart"), i18n.T("Restart helper")).Clicked() {
				actions.restartHelper()
			}
		})
	case state.DevicesError != "":
		pageNotice(c, "audio-err", noticeError, i18n.T("Voxt can’t see your microphones"), state.DevicesError, nil)
	}
	settingGroup(c, "", func() {
		microphoneRow(c, state, actions)
		title := i18n.T("Order of preference")
		navRow(c, "audio-order", title, "", i18n.N(len(state.Devices), "%d microphone", "%d microphones", len(state.Devices)), func() { local.orderOpen = !local.orderOpen })
		if local.orderOpen && settingsTextMatches(settingsSearchQuery, title) {
			groupBlock(c, func() { microphoneOrder(c, state, actions) })
		}
		title = i18n.T("Mute other audio while recording")
		settingRowTip(c, "audio-mute", title, i18n.T("Mute playback during voice input, except while a Voxt meeting is active. A device you muted yourself stays muted."), func() {
			if toggle(c.Key("audio-mute-switch"), &local.muteOutput).Label(title).Changed() {
				actions.setMuteOutput(local.muteOutput)
			}
		})
		title = i18n.T("Longest recording")
		settingRowTip(c, "audio-length", title, i18n.T("Stops a recording at this length and recognises it; the recording window warns in the last minute."), func() {
			minutes := []float64{0, 10, 30, 60}
			if !slices.Contains(minutes, state.MaxMinutes) { // the settings file's own
				minutes = append(minutes, state.MaxMinutes)
				slices.Sort(minutes)
			}
			labels := make([]string, len(minutes))
			for i, m := range minutes {
				labels[i] = i18n.N(int(m), "%s minute", "%s minutes", strconv.FormatFloat(m, 'f', -1, 64))
			}
			labels[0] = i18n.T("No limit")
			selected := labels[slices.Index(minutes, state.MaxMinutes)]
			if ui.Select(c.Key("audio-length-select"), &selected, labels).Label(title).Width(px(t, 160)).Changed() {
				actions.setMaxMinutes(minutes[slices.Index(labels, selected)])
			}
		})
	})
	settingGroup(c, i18n.T("Voiceprint"), func() { voiceprintSettings(c, state, actions, local) })
	settingGroup(c, i18n.T("Sounds"), func() { soundsRow(c, state.Sounds, actions) })
}

func voiceprintSettings(c *ui.Context, state settingsAudioViewState, actions settingsAudioActions, local *settingsAudioLocalUI) {
	t := c.Theme()
	vp := state.Voiceprint
	local.voiceprintEnabled = vp.Enabled
	title := i18n.T("Only recognize my voice")
	settingRowTip(c, "audio-vp-enable", title, i18n.T("Verify recordings locally with 3D-Speaker CAM++ and discard speech that does not match your enrolled voiceprint."), func() {
		if toggle(c.Key("audio-vp-switch"), &local.voiceprintEnabled).Label(title).Disabled(vp.Busy || vp.SampleCount == 0).Changed() {
			actions.setVoiceprintEnabled(local.voiceprintEnabled)
		}
	})
	statusText := i18n.T("Not enrolled")
	if vp.SampleCount > 0 {
		statusText = i18n.N(vp.SampleCount, "Enrolled (%d sample)", "Enrolled (%d samples)", vp.SampleCount)
	}
	if vp.Status != "" {
		statusText = vp.Status
	}
	if vp.Error != "" {
		statusText = vp.Error
	}
	settingRowNoteTip(c, "audio-vp-enroll", i18n.T("Owner voiceprint"), i18n.T("Record 2-3 short samples of your normal speaking voice. Stored locally on this Mac only."), statusText, func() {
		ui.Row(c).Gap(px(t, sp2)).AlignItems(ui.Center).Children(func() {
			if ui.Button(c.Key("audio-vp-record"), i18n.T("Record sample")).Disabled(vp.Busy || !state.HelperReady).Clicked() {
				actions.enrollVoiceprintSample()
			}
			if ui.Button(c.Key("audio-vp-test"), i18n.T("Test")).Disabled(vp.Busy || !state.HelperReady || vp.SampleCount == 0).Clicked() {
				actions.testVoiceprint()
			}
			if vp.SampleCount > 0 {
				if ui.Button(c.Key("audio-vp-clear"), i18n.T("Reset")).Disabled(vp.Busy).Clicked() {
					actions.clearVoiceprint()
				}
			}
		})
	})
	sensTitle := i18n.T("Match sensitivity")
	settingRowTip(c, "audio-vp-threshold", sensTitle, i18n.T("Higher threshold rejects other speakers more strictly."), func() {
		levels := []float64{0.45, 0.55, 0.65}
		labels := []string{i18n.T("Relaxed (0.45)"), i18n.T("Balanced (0.55)"), i18n.T("Strict (0.65)")}
		best := 1
		for i, v := range levels {
			if vp.Threshold >= v-0.05 && vp.Threshold <= v+0.05 {
				best = i
				break
			}
		}
		selected := labels[best]
		if ui.Select(c.Key("audio-vp-sens-select"), &selected, labels).Label(sensTitle).Width(px(t, 160)).Changed() {
			if idx := slices.Index(labels, selected); idx >= 0 {
				actions.setVoiceprintThreshold(levels[idx])
			}
		}
	})
}

// microphoneRow picks the microphone to try first; the system's own empties the list.
func microphoneRow(c *ui.Context, state settingsAudioViewState, actions settingsAudioActions) {
	t := c.Theme()
	title, system := i18n.T("Microphone"), i18n.Platform("Same as macOS", "Same as Windows")
	labels, ids := []string{system}, []string{""}
	add := func(device settingsAudioDeviceViewState) {
		name := device.Name
		if !device.Present {
			name = i18n.T("%s (not connected)", name)
		}
		if slices.Contains(labels, name) {
			name += " (" + device.ID + ")" // two microphones of one name
		}
		labels, ids = append(labels, name), append(ids, device.ID)
	}
	note := ""
	for i, device := range state.Devices {
		add(device)
		if i > 0 && device.InUse {
			note = i18n.T("Using %s for now", device.Name)
		}
	}
	for _, device := range state.OtherDevices {
		add(device)
		if len(state.Devices) > 0 && device.InUse {
			note = i18n.T("Using %s for now", device.Name)
		}
	}
	selected := labels[min(1, len(state.Devices))]
	settingRowNoteTip(c, "audio-microphone", title, i18n.T("Voxt uses the first one in your list that’s connected"), note, func() {
		if ui.Select(c.Key("audio-microphone-select"), &selected, labels).Label(title).Width(px(t, 240)).Shrink(1).MinWidth(px(t, 140)).Changed() {
			actions.chooseDevice(ids[slices.Index(labels, selected)])
		}
	})
}

// microphoneOrder is the list Voxt goes through, and the inputs to add to it.
func microphoneOrder(c *ui.Context, state settingsAudioViewState, actions settingsAudioActions) {
	t := c.Theme()
	k := tok(t)
	if len(state.Devices) == 0 {
		caption(c, i18n.T("No microphone chosen, so Voxt records from the system's default input."))
	}
	for index, device := range state.Devices {
		ui.Row(c.Key("audio-dev-" + device.ID)).Gap(px(t, sp2)).AlignItems(ui.Center).Children(func() {
			ui.Text(c, strconv.Itoa(index+1)).FontSize(px(t, fsCaption)).TextColor(k.Text3).Width(px(t, 14)).Shrink(0)
			deviceName(c, device.Name, device.Notes, device.InUse, device.Present)
			if iconButton(c.Key("up"), icons.AltArrowUp, i18n.T("Move %s up", device.Name)).Disabled(index == 0).Clicked() {
				actions.moveDevice(device.ID, -1)
			}
			if iconButton(c.Key("down"), icons.AltArrowDown, i18n.T("Move %s down", device.Name)).Disabled(index == len(state.Devices)-1).Clicked() {
				actions.moveDevice(device.ID, 1)
			}
			if iconButton(c.Key("remove"), icons.Close, i18n.T("Remove %s", device.Name)).Clicked() {
				actions.removeDevice(device.ID)
			}
		})
	}
	ui.Row(c).Gap(px(t, sp2)).AlignItems(ui.Center).Children(func() {
		caption(c, i18n.T("Other microphones")).Grow(1)
		if iconButton(c.Key("audio-refresh"), icons.Refresh, i18n.T("Refresh microphones")).Disabled(!state.HelperReady).Clicked() {
			actions.loadDevices()
		}
	})
	if state.DevicesRead && len(state.OtherDevices) == 0 {
		caption(c, i18n.T("No other microphone is connected."))
	}
	for _, device := range state.OtherDevices {
		ui.Row(c.Key("audio-other-" + device.ID)).Gap(px(t, sp2)).AlignItems(ui.Center).Children(func() {
			deviceName(c, device.Name, device.Notes, device.InUse, device.Present)
			if ghostIconButton(c.Key("add"), icons.Add, i18n.T("Add")).Label(i18n.T("Add %s", device.Name)).Shrink(0).Clicked() {
				actions.addDevice(device.ID)
			}
		})
	}
}

// deviceName is an input's name and, under it, notes on its state; a
// check marks the one that records now, and a grey name one that is not
// connected.
func deviceName(c *ui.Context, name, notes string, inUse, present bool) {
	t := c.Theme()
	k := tok(t)
	ic, col := icons.VoxtMicrophone, k.Text3
	if inUse {
		ic, col = icons.CheckCircle, k.Accent
	}
	ui.Icon(c, ic.Linear).Size(px(t, 16), px(t, 16)).TextColor(col).Shrink(0)
	ui.Column(c).Grow(1).MinWidth(0).Gap(px(t, 2)).Children(func() {
		tx := truncText(c, name)
		if !present {
			tx.TextColor(k.Text2)
		}
		if notes != "" {
			ui.Text(c, notes).FontSize(px(t, fsCaption)).TextColor(k.Text2).SingleLine().Ellipsis("…").MinWidth(0)
		}
	})
}
