package main

// Settings → Tasks (/settings/tasks): the shortcut, the folder tasks work
// in, and whether they ask before they change files elsewhere.

import (
	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/icons"
)

type settingsTasksLocalUI struct {
	taskShortcut keyRow
	taskBackup   bool
}

func tasksSettings(c *ui.Context, state settingsTasksViewState, actions settingsTasksActions, local *settingsTasksLocalUI) {
	if len(state.Models) > 0 {
		model := state.Model
		title := i18n.T("Task model")
		settingRowNoteTip(c, "tasks-model-row", title, i18n.T("Set up a Chat Completions model in Language models. It must support streaming and tool calls. Follow-ups require the original model and address."), state.Address, func() {
			if ui.Select(c.Key("tasks-model"), &model, settingsLanguageLabels(state.Models)).Label(title).Width(px(c.Theme(), 260)).Disabled(state.Busy).Changed() && !state.Busy {
				for _, option := range state.Models {
					if model == option.Label {
						actions.setTaskModel(option.Code)
						break
					}
				}
			}
		})
	}
	row := &local.taskShortcut
	settingRow(c, "tasks-keys-row", i18n.T("Shortcut"), "", func() {
		options := make([]string, 0, len(state.KeyOptions))
		byLabel := map[string]string{}
		for _, option := range state.KeyOptions {
			options = append(options, option.Label)
			byLabel[option.Label] = option.Keys
		}
		row.sel = state.Keys
		if row.custom {
			row.sel = i18n.T("Custom…")
		}
		if ui.Select(c.Key("tasks-keys"), &row.sel, options).Label(i18n.T("Keys to speak a task")).Width(px(c.Theme(), 180)).Changed() {
			if row.sel == i18n.T("Custom…") {
				*row = keyRow{custom: true, text: state.Recorder.RawKeys}
			} else if keys, ok := byLabel[row.sel]; ok {
				if row.recFocused {
					actions.cancelHotkeyRecord()
				}
				*row = keyRow{}
				actions.setTaskKeys(keys)
			}
		}
	})
	if row.custom {
		keysField(c, row, i18n.T("Custom keys to speak a task"), actions.setTaskKeys, state.Recorder, actions)
	}
	if state.Recorder.RawKeys != "" && !row.custom {
		title := i18n.T("Shortcut trigger")
		note := ""
		if state.Trigger != 0 {
			note = i18n.T("Works only with Accessibility access.")
		}
		settingRow(c, "tasks-trigger-row", title, note, func() {
			if shortcutTrigger(c.Key("tasks-trigger"), &state.Trigger).Label(title).Changed() {
				actions.setTaskTrigger(state.Trigger)
			}
		})
	}
	problemLines(c, state.Problems)
	capsule := i18n.T("Show floating task capsule")
	settingRow(c, "tasks-capsule-row", capsule, i18n.T("Keep a small status window visible when the task card is collapsed. Shortcuts and approval requests still work when this is off."), func() {
		if ui.Switch(c.Key("tasks-capsule"), &state.Capsule).Label(capsule).Changed() {
			actions.setTaskCapsule(state.Capsule)
		}
	})
	settingRowNoteTip(c, "tasks-folder-row", i18n.T("Task folder"), i18n.T("Where tasks work and put their files."), state.Folder, func() {
		if ghostButton(c.Key("tasks-folder"), i18n.T("Choose…")).Clicked() {
			actions.chooseTasksFolder()
		}
	})
	backup := i18n.T("Back up the task folder")
	settingRowNoteTip(c, "tasks-backup-row", backup, i18n.T("Use up to 10,000 entries and 256 MiB per folder. Links are stored without following them. Each version can be up to 256 MiB. ZIPs and versions each have a 1 GiB limit."), i18n.T("Save a ZIP before each turn, excluding .trash. Keep previous versions for built-in edits and writes. If a backup fails, block that step."), func() {
		dropButton(c.Key("tasks-show-backups"), icons.FolderOpen, i18n.T("Show backups")).Menu(func(m *ui.Menu) {
			if m.Item(i18n.T("ZIP archives")).Chosen() {
				actions.showTaskBackups(false)
			}
			if m.Item(i18n.T("File versions")).Chosen() {
				actions.showTaskBackups(true)
			}
		})
		local.taskBackup = state.Backup
		if ui.Switch(c.Key("tasks-backup"), &local.taskBackup).Label(backup).Changed() {
			actions.setTaskBackup(local.taskBackup)
		}
	})
	title := i18n.T("Task permissions")
	settingRowNoteTip(c, "tasks-permission-row", title, i18n.T("Applies from the next turn to text documents in your home folder. Commands, sensitive files and screen confirmations still need approval."), state.PermissionNote, func() {
		mode := state.Permission
		if ui.Select(c.Key("tasks-permission"), &mode, settingsLanguageLabels(state.Permissions)).Label(title).Width(px(c.Theme(), 230)).Changed() {
			for _, option := range state.Permissions {
				if mode == option.Label {
					actions.setTaskPermission(option.Code)
					break
				}
			}
		}
	})
	if state.CanRevoke {
		settingRowNote(c, "tasks-revoke-row", i18n.T("Current turns"), i18n.T("Stop automatic approvals for all current turns."), func() {
			if ghostButton(c.Key("tasks-revoke"), i18n.T("Revoke access")).Clicked() {
				actions.revokeTaskPermissions()
			}
		})
	}

	computer := i18n.T("Control Mac apps and browsers")
	settingRowNote(c, "tasks-computer", computer, i18n.T("An exact HTTPS link you ask to open can launch directly in separate, muted Chrome. You can allow repeated reads of one site for this turn. Other links, clicks, typing and Mac app actions still ask first. Page or app contents may go to your task model."), func() {
		if ui.Switch(c.Key("computer"), &state.Computer).Label(computer).Disabled(state.Busy).Changed() && !state.Busy {
			actions.setTaskComputer(state.Computer)
		}
	})
	if state.Computer {
		remember := i18n.T("Remember mailbox sign-in")
		settingRowNote(c, "tasks-remember-mail", remember, i18n.T("Keep sign-in data for Gmail or Outlook in a separate Chrome profile on this Mac. Each task still asks for access. Turning this off stops reuse without deleting saved data."), func() {
			if ui.Switch(c.Key("remember-mail"), &state.RememberMail).Label(remember).Disabled(state.Busy).Changed() && !state.Busy {
				actions.setTaskRememberMail(state.RememberMail)
			}
		})
		taskPermissionRows(c, state.Setup, actions)
	}
}

func taskPermissionRows(c *ui.Context, setup *taskComputerSetup, actions settingsTasksActions) {
	if setup == nil {
		setup = &taskComputerSetup{}
	}
	t := c.Theme()
	settingRowNote(c, "tasks-computer-helper", i18n.T("Computer permissions"), i18n.T("In System Settings, enable DSH Computer Use. Background Chrome does not need these permissions."), func() {
		if !setup.Checked || !setup.Access || !setup.Screen {
			if ghostButton(c.Key("setup"), i18n.T("Request permissions in order")).Tooltip(i18n.T("Return here after enabling Accessibility to continue to optional Screen Recording.")).Disabled(setup.Checking).Clicked() {
				actions.showTaskComputerHelper()
			}
		}
		if secondaryIconButton(c.Key("recheck"), icons.Refresh, i18n.T("Check again")).Label(i18n.T("Check again")).Disabled(setup.Checking).Clicked() {
			actions.checkTaskComputer(false)
		}
	})
	row := func(key, title, note, button, pane string, allowed, optional bool) {
		settingRowNote(c, key, title, note, func() {
			switch {
			case setup.Checking:
				statusChecking(c, i18n.T("Checking…"))
			case setup.Failed:
				statusMark(c, icons.DangerTriangle, t.Warning, i18n.T("Unable to check")).Tooltip(i18n.T("Could not verify the DeepSeek Harness helper. Check that the desktop app is installed."))
			case !setup.Checked:
				statusMark(c, icons.InfoCircle, tok(t).Text2, i18n.T("Not checked"))
			case allowed:
				statusMark(c, icons.CheckCircle, t.Success, i18n.T("Allowed"))
			case optional:
				statusMark(c, icons.InfoCircle, tok(t).Text2, i18n.T("Not allowed"))
			default:
				statusMark(c, icons.DangerTriangle, t.Warning, i18n.T("Not allowed"))
			}
			if !setup.Checking && (!allowed || !setup.Checked) && ghostIconButton(c.Key("open"), icons.SquareArrowRightUp, button).Label(button).Clicked() {
				actions.openPrivacy(c.Services(), pane)
			}
		})
	}
	row("tasks-computer-access", i18n.T("Accessibility"), i18n.T("Read controls, type and click in Mac apps."), i18n.T("Open Accessibility"), privacyAccessibility, setup.Access, false)
	row("tasks-computer-screen", i18n.T("Screen Recording"), i18n.T("Optional for screenshots. Allows access to screen contents and system audio."), i18n.T("Open Screen Recording"), privacyScreenCapture, setup.Screen, true)
}
