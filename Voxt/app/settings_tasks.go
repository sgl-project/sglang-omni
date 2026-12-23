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
	taskAsk      bool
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
	title := i18n.T("Ask before changing other files")
	settingRowNote(c, "tasks-ask-row", title, i18n.T("When on, tasks ask before changing files outside the task and temporary folders. Voxt saves a local copy before an approved file edit. Approving a command allows the entire command. Tasks can still read files and use the web."), func() {
		local.taskAsk = state.Ask
		if ui.Switch(c.Key("tasks-ask"), &local.taskAsk).Label(title).Changed() {
			actions.setTaskAsk(local.taskAsk)
		}
	})
}
