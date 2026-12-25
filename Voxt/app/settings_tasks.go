package main

// Settings → Tasks (/settings/tasks): the shortcut, the folder tasks work
// in, and whether they ask before they change files elsewhere.

import (
	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/icons"
)

type settingsTasksLocalUI struct {
	taskAsk     bool
	taskBackup  bool
	taskCapsule bool
}

func tasksSettings(c *ui.Context, state settingsTasksViewState, actions settingsTasksActions, local *settingsTasksLocalUI) {
	settingRowNoteTip(c, "tasks-folder-row", i18n.T("Task folder"), i18n.T("Where tasks work and put their files."), state.Folder, func() {
		if ghostButton(c.Key("tasks-folder"), i18n.T("Choose…")).Clicked() {
			actions.chooseTasksFolder()
		}
	})
	ask := i18n.T("Ask before changing other files")
	settingRow(c, "tasks-ask-row", ask, i18n.T("Files outside the task folder. Off, tasks can edit or delete any file"), func() {
		local.taskAsk = state.Ask
		if toggle(c.Key("tasks-ask"), &local.taskAsk).Label(ask).Changed() {
			actions.setTaskAsk(local.taskAsk)
		}
	})
	backup := i18n.T("Back up the folder before each turn")
	settingRowNoteTip(c, "tasks-backup-row", backup, i18n.T("Use up to 10,000 entries and 256 MiB per folder. Links are stored without following them. Each version can be up to 256 MiB. ZIPs and versions each have a 1 GiB limit."), i18n.T("Keeps earlier versions of edited files too. A backup that fails stops the turn"), func() {
		dropButton(c.Key("tasks-show-backups"), icons.FolderOpen, i18n.T("Show backups")).Menu(func(m *ui.Menu) {
			if m.Item(i18n.T("ZIP archives")).Chosen() {
				actions.showTaskBackups(false)
			}
			if m.Item(i18n.T("File versions")).Chosen() {
				actions.showTaskBackups(true)
			}
		})
		local.taskBackup = state.Backup
		if toggle(c.Key("tasks-backup"), &local.taskBackup).Label(backup).Changed() {
			actions.setTaskBackup(local.taskBackup)
		}
	})
	capsule := i18n.T("Show floating task capsule")
	settingRowTip(c, "tasks-capsule-row", capsule, i18n.T("Keep a small status window visible when the task card is collapsed. Shortcuts and approval requests still work when this is off."), func() {
		local.taskCapsule = state.Capsule
		if toggle(c.Key("tasks-capsule"), &local.taskCapsule).Label(capsule).Changed() {
			actions.setTaskCapsule(local.taskCapsule)
		}
	})
}

// taskModelRow is Settings → General's Model for tasks.
func taskModelRow(c *ui.Context, state *settingsTasksViewState, actions interface{ setTaskModel(id string) }) {
	model := state.Model
	title := i18n.T("Model for tasks")
	settingRowTip(c, "tasks-model-row", title, i18n.T("Set up a Chat Completions model in AI and speech. It must support streaming and tool calls. Follow-ups require the original model and address."), func() {
		if ui.Select(c.Key("tasks-model"), &model, settingsLanguageLabels(state.Models)).Label(title).Width(px(c.Theme(), 260)).Shrink(1).MinWidth(px(c.Theme(), 160)).Disabled(state.Busy).Changed() && !state.Busy {
			actions.setTaskModel(settingsLanguageCode(model, state.Models))
		}
	})
}
