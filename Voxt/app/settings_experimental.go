package main

// Settings → Experimental (/settings/experimental): features that are
// still experiments, with their shortcuts and usage notes.

import (
	"strconv"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
)

type settingsExperimentalLocalUI struct {
	sessionsOn     bool
	powerSaving    bool
	liveOnly       bool
	aneModel       int
	sessions       [4]keyRow
	sessionEditing [4]bool
}

func experimentalSettings(c *ui.Context, state settingsExperimentalViewState, actions settingsExperimentalActions, local *settingsExperimentalLocalUI) {
	t := c.Theme()
	title := i18n.T("Tasks with DeepSeek Harness")
	note := i18n.T("Set up DeepSeek Harness in Tasks. Choose a model in Settings → Tasks.")
	if state.TasksBusy {
		note = i18n.T("Finish setup and stop any running tasks or background services before turning this off.")
	}
	if state.SGLive != nil {
		title = i18n.T("Tasks with SGLive")
		if !state.TasksBusy {
			note = i18n.T("Tasks go to the SGLive gateway that Voxt was started with.")
		}
	}
	settingRowNote(c, "ex-tasks", title, note, func() {
		if state.TasksOn && ui.Button(c.Key("ex-open-tasks"), i18n.T("Open Tasks")).Clicked() {
			actions.openShortcutFeature(tasksPath)
		}
		if ui.Switch(c.Key("ex-tasks-switch"), &state.TasksOn).Label(title).Disabled(state.TasksBusy).Changed() && !state.TasksBusy {
			actions.setTasksOn(state.TasksOn)
		}
	})
	if state.SGLive != nil {
		sgliveSettings(c, *state.SGLive, actions)
	}
	settingRow(c, "ex-sessions", i18n.T("Sessions (experimental)"), i18n.T("Each session keeps its own card and conversation. The session row on the card, the Rewrite card included, switches sessions, adds one with +, deletes the current one with × and renames one on a double-click; the menu bar lists them too. Privacy's history keeps sessions and their titles after a restart."), func() {
		if ui.Switch(c.Key("ex-sessions-switch"), &local.sessionsOn).Label(i18n.T("Sessions (experimental)")).Changed() {
			actions.setSessionsOn(local.sessionsOn)
		}
	})
	if state.SessionsUnsaved {
		notice(c, "ex-sessions-unsaved", noticeWarn,
			i18n.T("History is off, so sessions end when Voxt quits. Turn on Keep a history in Privacy to keep them."),
			"", func() {
				if ui.Button(c.Key("ex-open-privacy"), i18n.T("Open Privacy")).Clicked() {
					actions.openShortcutFeature("/settings/privacy")
				}
			}, nil)
	}
	for n := range state.Sessions {
		if !state.SessionsOn {
			break
		}
		slot := &state.Sessions[n]
		i := slot.Slot
		settingRowUnder(c, "ex-session-"+strconv.Itoa(i+1), slot.Title, "", func() {
			if local.sessionEditing[i] {
				keysField(c, &local.sessions[i], slot.Title, func(keys string) {
					actions.setSessionKeys(i, keys)
					local.sessionEditing[i] = false
				}, slot.Recorder, actions)
				return
			}
			ui.Row(c).Gap(px(t, sp2)).AlignItems(ui.Center).Children(func() {
				kbd(c, slot.Recorder.DisplayedKeys)
				if ghostButton(c.Key("change"), i18n.T("Change…")).Clicked() {
					local.sessionEditing[i] = true
					local.sessions[i] = keyRow{}
				}
			})
		})
		if len(slot.Problems) > 0 {
			problemLines(c, slot.Problems)
		}
	}
	powerSavingSettings(c, state.PowerSaving, actions, local)
	tuningSettings(c, state.Tuning, actions) // settings_tuning_view.go
}

// sgliveSettings lists what macOS must allow the app that runs the SGLive
// gateway, or Voxt if the gateway leaves the screen to it. Only a connection tells which.
func sgliveSettings(c *ui.Context, state sgliveSettingsViewState, actions settingsExperimentalActions) {
	t := c.Theme()
	ui.Divider(c).Margin(px(t, sp1), 0)
	sectionTitle(c, "SGLive")
	caption(c, i18n.T("Usually the SGLive gateway reads and controls the screen, and the app that started it, such as Terminal, needs these permissions. If the gateway leaves the screen to Voxt, Voxt needs them. A gateway that only uses its own browser needs neither."))
	settingRow(c, "ex-sglive-screen", i18n.T("Screen Recording"), i18n.T("To take pictures of the screen."), func() {
		permissionBadge(c, state.ScreenRecording)
		permissionOpen(c, "ex-sglive-screen-open", state.ScreenRecording, actions)
	})
	settingRow(c, "ex-sglive-access", i18n.T("Accessibility"), i18n.T("To read what is on the screen, click and type."), func() {
		permissionBadge(c, state.Accessibility)
		permissionOpen(c, "ex-sglive-access-open", state.Accessibility, actions)
	})
	ui.Divider(c).Margin(px(t, sp1), 0)
}

// powerSavingSettings draws Power-saving meeting mode between two lines: the
// switch with the chosen model's state under it, the model picker with each
// model's download and Delete buttons, and Keep the live transcript while the
// switch is on. The switch turns on only once the chosen model is ready, and
// is locked during a meeting.
func powerSavingSettings(c *ui.Context, state powerSavingViewState, actions settingsExperimentalActions, local *settingsExperimentalLocalUI) {
	t := c.Theme()
	ui.Divider(c).Margin(px(t, sp1), 0)
	powerSavingRows(c, state, actions, local)
	ui.Divider(c).Margin(px(t, sp1), 0)
}

func powerSavingRows(c *ui.Context, state powerSavingViewState, actions settingsExperimentalActions, local *settingsExperimentalLocalUI) {
	t := c.Theme()
	settingRowNoteTip(c, "ex-power-saving", i18n.T("Power-saving meeting mode (experimental)"), i18n.T("Meetings are recognised on the Neural Engine with Cohere Transcribe 2, and Nemotron 3 tells the speakers apart. This uses less power than running the speech model on the GPU. The dictionary is not used, so names and terms are recognised less accurately. For a more accurate transcript, choose Reprocess with the speech model in the meeting's ••• menu."), state.Status, func() {
		if ui.Switch(c.Key("ex-power-saving-switch"), &local.powerSaving).Label(i18n.T("Power-saving meeting mode (experimental)")).Disabled(state.Locked || !state.On && !state.CanTurnOn).Changed() {
			actions.setMeetingPowerSaving(local.powerSaving)
		}
	})
	if state.Warning != "" {
		var retry func()
		if state.CanRetryNeeds {
			retry = func() {
				if ui.Button(c.Key("retry"), i18n.T("Try again")).Clicked() {
					actions.retryMeetingANENeeds()
				}
			}
		}
		notice(c, "ex-power-saving-warning", noticeWarn, state.Warning, "", retry, nil)
	}
	if len(state.Models) == 0 {
		return
	}
	ui.Column(c).Gap(px(t, sp2)).Children(func() {
		if len(state.Choices) > 1 && ui.Segmented(c.Key("ex-ane-model"), &local.aneModel, state.Choices...).Label(i18n.T("Model")).Disabled(state.ModelLocked).Changed() {
			actions.setMeetingANEModel(state.Models[local.aneModel].ID)
		}
		if state.LockNote != "" {
			caption(c, state.LockNote)
		}
		for _, m := range state.Models {
			aneModelRow(c, m, actions)
		}
		if state.NeedsNote != "" {
			caption(c, state.NeedsNote)
		}
	})
	if state.On {
		settingRowNote(c, "ex-live-only", i18n.T("Keep the live transcript"), i18n.T("When a meeting ends, keep the transcript shown during recording. The recording is not transcribed again. Reprocess transcript in the meeting's ••• menu still works."), func() {
			if ui.Switch(c.Key("ex-live-only-switch"), &local.liveOnly).Label(i18n.T("Keep the live transcript")).Changed() {
				actions.setMeetingPowerSavingLiveOnly(local.liveOnly)
			}
		})
	}
}

// aneModelRow shows a model's name, what it is good for, its download
// state, and Download, Cancel or Delete.
func aneModelRow(c *ui.Context, m aneModelViewState, actions settingsExperimentalActions) {
	t := c.Theme()
	ui.Column(c.Key("ex-ane-" + m.ID)).Gap(px(t, sp1)).Children(func() {
		ui.Row(c).Gap(px(t, sp2)).AlignItems(ui.Center).Children(func() {
			ui.Text(c, m.Name).Grow(1)
			if m.CanDownload && ui.Button(c.Key("download"), i18n.T("Download")).Clicked() {
				actions.downloadMeetingANE(m.ID)
			}
			if m.CanCancel && ghostButton(c.Key("cancel"), i18n.T("Cancel")).Clicked() {
				actions.cancelMeetingANE(m.ID)
			}
			if m.CanDelete && ghostButton(c.Key("delete"), i18n.T("Delete model")).Clicked() {
				actions.deleteMeetingANE(m.ID)
			}
		})
		caption(c, m.About)
		caption(c, m.Size)
		if m.CanCancel {
			ui.Progress(c, m.Progress)
		}
		if m.Error != "" {
			notice(c, "error", noticeWarn, m.Error, "", nil, nil)
		}
	})
}
