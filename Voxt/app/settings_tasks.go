package main

// Settings → Tasks (/settings/tasks): the shortcut, the folder tasks work
// in, and whether they ask before they change files elsewhere.

import (
	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
)

type settingsTasksLocalUI struct {
	taskKeys   string // the shortcut shown in the list
	taskAsk    bool
	taskBackup bool
}

func tasksSettings(c *ui.Context, state settingsTasksViewState, actions settingsTasksActions, local *settingsTasksLocalUI) {
	settingRow(c, "tasks-keys-row", i18n.T("Shortcut"), "", func() {
		options := make([]string, 0, len(state.KeyOptions))
		byLabel := map[string]string{}
		for _, option := range state.KeyOptions {
			options = append(options, option.Label)
			byLabel[option.Label] = option.Keys
		}
		local.taskKeys = state.Keys
		if ui.Select(c.Key("tasks-keys"), &local.taskKeys, options).Label(i18n.T("Keys to speak a task")).Width(px(c.Theme(), 180)).Changed() {
			if keys, ok := byLabel[local.taskKeys]; ok {
				actions.setTaskKeys(keys)
			}
		}
	})
	problemLines(c, state.Problems)
	settingRowNoteTip(c, "tasks-folder-row", i18n.T("Task folder"), i18n.T("Where tasks work and put their files."), state.Folder, func() {
		if ghostButton(c.Key("tasks-folder"), i18n.T("Choose…")).Clicked() {
			actions.chooseTasksFolder()
		}
	})
	backup := i18n.T("Back up the task folder")
	settingRowNoteTip(c, "tasks-backup-row", backup, i18n.T("Use a folder with up to 10,000 entries, 256 MiB and no links or special files. Move older backups out when they reach 1 GiB."), i18n.T("Save a local ZIP before each turn, excluding .trash. If the backup fails, the request stays here."), func() {
		if ghostButton(c.Key("tasks-show-backups"), i18n.T("Show backups")).Clicked() {
			actions.showTaskBackups()
		}
		local.taskBackup = state.Backup
		if ui.Switch(c.Key("tasks-backup"), &local.taskBackup).Label(backup).Changed() {
			actions.setTaskBackup(local.taskBackup)
		}
	})
	title := i18n.T("Ask before changing other files")
	settingRowNote(c, "tasks-ask-row", title, i18n.T("When on, tasks ask before changing files outside the task and temporary folders. Approving a command allows the entire command. Tasks can still read files and use the web."), func() {
		local.taskAsk = state.Ask
		if ui.Switch(c.Key("tasks-ask"), &local.taskAsk).Label(title).Changed() {
			actions.setTaskAsk(local.taskAsk)
		}
	})
}
