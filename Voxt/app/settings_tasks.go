package main

// Settings → Tasks (/settings/tasks): the shortcut, the folder tasks work
// in, and whether they ask before they change files elsewhere.

import (
	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/icons"
)

type settingsTasksLocalUI struct {
	taskBackup  bool
	taskCapsule bool
}

func tasksSettings(c *ui.Context, state settingsTasksViewState, actions settingsTasksActions, local *settingsTasksLocalUI) {
	switchTitle := i18n.T("Use Vocode")
	settingRow(c, "tasks-on-row", switchTitle, "", func() {
		on := state.On
		if toggle(c.Key("tasks-on"), &on).Label(switchTitle).Changed() {
			actions.setTasksFeatureOn(on)
		}
	})
	if !state.On {
		return
	}
	if len(state.Models) > 0 {
		taskModelRow(c, &state, actions)
	}
	featureShortcutRows(c, state.Shortcuts, actions)
	settingRowNoteTip(c, "tasks-folder-row", i18n.T("Task folder"), i18n.T("Where tasks work and put their files."), state.Folder, func() {
		if ghostButton(c.Key("tasks-folder"), i18n.T("Choose…")).Clicked() {
			actions.chooseTasksFolder()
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
	title := i18n.T("Task permissions")
	settingRowNoteTip(c, "tasks-permission-row", title, i18n.T("Applies next turn to text documents in your home folder. Reading outside the task folder needs separate approval."), state.PermissionNote, func() {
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
		settingRowNote(c, "tasks-revoke-row", i18n.T("Current tasks"), i18n.T("Take back what you allowed for longer than one step in every task."), func() {
			if ghostButton(c.Key("tasks-revoke"), i18n.T("Revoke access")).Clicked() {
				actions.revokeTaskPermissions()
			}
		})
	}

	computer := i18n.Platform("Control Mac apps and browsers", "Control Windows apps and browsers")
	settingRowNote(c, "tasks-computer", computer, i18n.Platform("Mac app actions need approval. You can allow repeated Apple Mail reads for one turn. App or page contents may go to the task model.", "App actions need approval. App or page contents may go to the task model."), func() {
		if ui.Switch(c.Key("computer"), &state.Computer).Label(computer).Disabled(state.Busy).Changed() && !state.Busy {
			actions.setTaskComputer(state.Computer)
		}
	})
	if state.Computer {
		taskAccountRow(c, state, actions)
		if !state.Chrome {
			remember := i18n.T("Remember sign-ins")
			settingRowNote(c, "tasks-remember-mail", remember, i18n.Platform("Keep the sign-ins you make in the task browser in separate Chrome profiles on this Mac, one for each site. Each task still asks for access. Turning this off stops reuse without deleting saved data.", "Keep the sign-ins you make in the task browser in separate Chrome profiles on this PC, one for each site. Each task still asks for access. Turning this off stops reuse without deleting saved data."), func() {
				if ui.Switch(c.Key("remember-mail"), &state.RememberMail).Label(remember).Disabled(state.Busy).Changed() && !state.Busy {
					actions.setTaskRememberMail(state.RememberMail)
				}
			})
		}
		if !state.NoPermissions {
			taskPermissionRows(c, state.Setup, actions)
		}
	}
	capsule := i18n.T("Show floating task capsule")
	settingRowTip(c, "tasks-capsule-row", capsule, i18n.T("Keep a small status window visible when the task card is collapsed. Shortcuts and approval requests still work when this is off."), func() {
		local.taskCapsule = state.Capsule
		if toggle(c.Key("tasks-capsule"), &local.taskCapsule).Label(capsule).Changed() {
			actions.setTaskCapsule(local.taskCapsule)
		}
	})
}

// taskAccountRow chooses the browser for sites that need the user's account.
func taskAccountRow(c *ui.Context, state settingsTasksViewState, actions settingsTasksActions) {
	title := i18n.T("When a site needs my account")
	options := []string{i18n.T("Use Voxt’s browser"), i18n.T("Use my Chrome (for developers)")}
	if state.NoOwnChrome {
		options = options[:1]
	}
	chosen, note := options[0], i18n.T("Isolated Chrome opens HTTPS links in your request without asking, unless they contain “?”. You can allow opening, reading, typing and ordinary clicks on a site for this task. Sending, buying, deleting and signing in always ask.")
	if state.Chrome {
		chosen, note = options[1], i18n.T("Not connected. Install the Voxt extension and its native host, then choose Connect in the extension after each start of Chrome.")
		if state.Setup != nil && state.Setup.Chrome {
			note = i18n.T("Connected. Tasks open the sites you allow or name in background tabs of your Chrome.")
		}
	}
	settingRowNoteTip(c, "tasks-account", title, i18n.T("A task in your Chrome acts as whoever is signed in there. Voxt cannot tell which account that is. Allowing a site covers what the task opens, reads and presses there, not what the page itself requests. Sending, buying, deleting and signing in still ask."), note, func() {
		if ui.Select(c.Key("tasks-account"), &chosen, options).Label(title).Width(px(c.Theme(), 260)).Disabled(state.Busy).Changed() && !state.Busy {
			actions.setTaskAccount(chosen == options[1])
		}
	})
}

// taskModelRow chooses the model for tasks.
func taskModelRow(c *ui.Context, state *settingsTasksViewState, actions interface{ setTaskModel(id string) }) {
	model := state.Model
	title := i18n.T("Model for tasks")
	settingRowTip(c, "tasks-model-row", title, i18n.T("Set up a Chat Completions model in Models. It must support streaming and tool calls. Follow-ups require the original model and address."), func() {
		if ui.Select(c.Key("tasks-model"), &model, settingsLanguageLabels(state.Models)).Label(title).Width(px(c.Theme(), 260)).Shrink(1).MinWidth(px(c.Theme(), 160)).Disabled(state.Busy).Changed() && !state.Busy {
			actions.setTaskModel(settingsLanguageCode(model, state.Models))
		}
	})
}

func taskPermissionRows(c *ui.Context, setup *taskComputerSetup, actions settingsTasksActions) {
	if setup == nil {
		setup = &taskComputerSetup{}
	}
	t := c.Theme()
	settingRowNote(c, "tasks-computer-helper", i18n.T("Computer permissions"), i18n.T("In System Settings, enable DSH Computer Use. Background Chrome does not need these permissions."), func() {
		if !setup.Checked || !setup.Access || !setup.Screen {
			if ghostButton(c.Key("setup"), i18n.T("Request permissions in order")).Tooltip(i18n.T("Return after enabling Accessibility")).Disabled(setup.Checking).Clicked() {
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
				statusMark(c, icons.DangerTriangle, t.Warning, i18n.T("Unable to check")).Tooltip(i18n.T("Check DeepSeek Harness installation"))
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
