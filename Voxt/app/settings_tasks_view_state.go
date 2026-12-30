package main

import (
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

type taskComputerSetup struct {
	serial   uint64
	awaiting string
	Failed   bool `json:"failed,omitempty"`
	Checking bool `json:"checking,omitempty"`
	Checked  bool `json:"checked,omitempty"`
	Access   bool `json:"access,omitempty"`
	Screen   bool `json:"screen,omitempty"`
	// Chrome: the Voxt extension in the user's own Chrome is connected.
	Chrome bool `json:"chrome,omitempty"`
}

type settingsTasksViewState struct {
	On             bool                        `json:"on"`
	Setup          *taskComputerSetup          `json:"setup,omitempty"`
	Chrome         bool                        `json:"chrome,omitempty"` // for sites that need the user's account
	Shortcuts      featureShortcutsViewState   `json:"shortcuts"`
	RememberMail   bool                        `json:"remember_mail,omitempty"`
	Computer       bool                        `json:"computer,omitempty"`
	Address        string                      `json:"address,omitempty"`
	Model          string                      `json:"model,omitempty"`
	Models         []settingsLanguageViewState `json:"models,omitempty"`
	Busy           bool                        `json:"busy,omitempty"`
	Folder         string                      `json:"folder"`
	Permission     string                      `json:"permission"`
	Permissions    []settingsLanguageViewState `json:"permissions"`
	CanRevoke      bool                        `json:"can_revoke,omitempty"`
	PermissionNote string                      `json:"permission_note"`
	Capsule        bool                        `json:"capsule,omitempty"`
	Backup         bool                        `json:"backup,omitempty"`
	// Windows: no Chrome of the user's for tasks (ownChromeHere), and no
	// permission to give the helper that controls apps.
	NoOwnChrome   bool `json:"no_own_chrome,omitempty"`
	NoPermissions bool `json:"no_permissions,omitempty"`
}

func buildSettingsTasksViewState(translator *i18n.Translator, f settings.Features, folder string) settingsTasksViewState {
	state := settingsTasksViewState{On: f.TasksOn, Folder: folder, Computer: f.TaskComputer, Chrome: f.TaskAccount == settings.TaskAccountChrome, RememberMail: f.TaskRememberMail, Backup: f.TaskBackup, Capsule: f.TaskCapsule,
		NoOwnChrome: !ownChromeHere, NoPermissions: !computerPermissionsHere}
	state.Permissions = []settingsLanguageViewState{
		{Code: settings.TaskAutomatic, Label: translator.T("Ask before changes")},
		{Code: settings.TaskCritical, Label: translator.T("Ask before overwrites")},
		{Code: settings.TaskAll, Label: translator.T("Allow document changes")},
	}
	mode := settings.TaskMode(f.TaskPermission)
	for _, option := range state.Permissions {
		if option.Code == mode {
			state.Permission = option.Label
		}
	}
	switch mode {
	case settings.TaskCritical:
		state.PermissionNote = translator.T("Ask before overwriting existing documents.")
	case settings.TaskAll:
		state.PermissionNote = translator.T("Create and overwrite ordinary documents without asking.")
	default:
		state.PermissionNote = translator.T("Ask before changes outside the task and temporary folders.")
	}

	return state
}
