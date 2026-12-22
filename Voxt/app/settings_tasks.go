package main

// Settings → Tasks (/settings/tasks): the shortcut, the folder tasks work
// in, and whether they ask before they change files elsewhere.

import (
	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/icons"
)

type settingsTasksLocalUI struct {
	taskKeys   string // the shortcut shown in the list
	taskAsk    bool
	taskBackup bool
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

	computer := i18n.T("Control Mac apps and browsers")
	settingRowNote(c, "tasks-computer", computer, i18n.T("Ask to open an exact HTTPS link to launch it directly in a separate, muted Chrome browser. Other links, page reads, clicks, typing and Mac app actions still ask first. Page or app contents may go to your task model."), func() {
		if ui.Switch(c.Key("computer"), &state.Computer).Label(computer).Disabled(state.Busy).Changed() && !state.Busy {
			actions.setTaskComputer(state.Computer)
		}
	})
	if state.Computer {
		taskPermissionRows(c, state.Setup, actions)
	}
}

func taskPermissionRows(c *ui.Context, setup *taskComputerSetup, actions settingsTasksActions) {
	if setup == nil {
		setup = &taskComputerSetup{}
	}
	label := i18n.T("Check and set up")
	if setup.Checking {
		label = i18n.T("Checking…")
	} else if setup.Checked {
		label = i18n.T("Check again")
	}
	settingRowNote(c, "tasks-computer-helper", i18n.T("Computer permissions"), i18n.T("Voxt finds DeepSeek Harness, including copies installed through Voxt. In System Settings, enable its helper “DSH Computer Use”. If missing, drag it from Finder, then check again. Background Chrome needs neither permission."), func() {
		if ghostButton(c.Key("show-computer-helper"), label).Disabled(setup.Checking).Clicked() && !setup.Checking {
			actions.showTaskComputerHelper()
		}
	})
	row := func(key, title, note, button, pane string, allowed bool) {
		if setup.Checked {
			if allowed {
				title = i18n.T("%s · Allowed", title)
			} else {
				title = i18n.T("%s · Not allowed", title)
			}
		}
		settingRowNote(c, key, title, note, func() {
			if ghostButton(c.Key("open"), button).Clicked() {
				actions.openPrivacy(c.Services(), pane)
			}
		})
	}
	row("tasks-computer-access", i18n.T("Accessibility"), i18n.T("Lets the DeepSeek Harness helper read controls, type and click in Mac apps. Select “DSH Computer Use” in System Settings."), i18n.T("Open Accessibility"), privacyAccessibility, setup.Access)
	row("tasks-computer-screen", i18n.T("Screen Recording"), i18n.T("Only needed for DeepSeek Harness screenshots. Allows access to screen contents and system audio. Website and mail sign-ins are separate."), i18n.T("Open Screen Recording"), privacyScreenCapture, setup.Screen)
}
