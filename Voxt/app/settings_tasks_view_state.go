package main

import (
	"github.com/sgl-project/sglang-omni/Voxt/internal/hotkey"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/uitext"
)

type taskComputerSetup struct {
	serial   uint64
	awaiting string
	Failed   bool `json:"failed,omitempty"`
	Checking bool `json:"checking,omitempty"`
	Checked  bool `json:"checked,omitempty"`
	Access   bool `json:"access,omitempty"`
	Screen   bool `json:"screen,omitempty"`
}

type settingsTasksViewState struct {
	Setup          *taskComputerSetup          `json:"setup,omitempty"`
	RememberMail   bool                        `json:"remember_mail,omitempty"`
	Computer       bool                        `json:"computer,omitempty"`
	Address        string                      `json:"address,omitempty"`
	Model          string                      `json:"model,omitempty"`
	Models         []settingsLanguageViewState `json:"models,omitempty"`
	Busy           bool                        `json:"busy,omitempty"`
	Keys           string                      `json:"keys"` // as the list names it
	Recorder       keyRecorderViewState        `json:"recorder"`
	Trigger        int                         `json:"trigger,omitempty"`
	KeyOptions     []notesKeyOptionViewState   `json:"key_options"`
	Problems       []string                    `json:"problems"` // of the shortcut
	Folder         string                      `json:"folder"`
	Permission     string                      `json:"permission"`
	Permissions    []settingsLanguageViewState `json:"permissions"`
	CanRevoke      bool                        `json:"can_revoke,omitempty"`
	PermissionNote string                      `json:"permission_note"`
	Capsule        bool                        `json:"capsule,omitempty"`
	Backup         bool                        `json:"backup,omitempty"`
}

func buildSettingsTasksViewState(translator *i18n.Translator, f settings.Features, folder string) settingsTasksViewState {
	options := notesKeyOptionsFor(translator, f.Task.Keys)
	state := settingsTasksViewState{
		Trigger: triggerIndex(f.Task.Trigger), Keys: notesChordLabelFor(translator, f.Task.Keys), KeyOptions: options,
		Problems: uitext.HotkeyProblemsFor(translator, f, hotkey.Task)[0], Folder: folder, Computer: f.TaskComputer, RememberMail: f.TaskRememberMail, Backup: f.TaskBackup, Capsule: f.TaskCapsule,
	}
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
	if f.Task.Keys == "" {
		state.Keys = translator.T("Off")
	}
	return state
}
