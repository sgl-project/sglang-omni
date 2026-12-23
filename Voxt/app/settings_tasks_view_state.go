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
	Setup       *taskComputerSetup          `json:"setup,omitempty"`
	Address     string                      `json:"address,omitempty"`
	Model       string                      `json:"model,omitempty"`
	Models      []settingsLanguageViewState `json:"models,omitempty"`
	Busy        bool                        `json:"busy,omitempty"`
	Keys        string                      `json:"keys"` // as the list names it
	Recorder    keyRecorderViewState        `json:"recorder"`
	Trigger     int                         `json:"trigger,omitempty"`
	KeyOptions  []notesKeyOptionViewState   `json:"key_options"`
	Problems    []string                    `json:"problems"` // of the shortcut
	Folder      string                      `json:"folder"`
	Ask         bool                        `json:"ask"`
	Computer    bool                        `json:"computer,omitempty"`
	Capsule     bool                        `json:"capsule,omitempty"`
	Backup      bool                        `json:"backup,omitempty"`
	SavedSites  map[string]bool             `json:"saved_sites,omitempty"`
	MailProfile bool                        `json:"mail_profile,omitempty"`
}

func buildSettingsTasksViewState(translator *i18n.Translator, f settings.Features, folder string) settingsTasksViewState {
	options := notesKeyOptionsFor(translator, f.Task.Keys)
	state := settingsTasksViewState{
		Trigger: triggerIndex(f.Task.Trigger), Keys: notesChordLabelFor(translator, f.Task.Keys), KeyOptions: options,
		Problems: uitext.HotkeyProblemsFor(translator, f, hotkey.Task)[0], Folder: folder, Computer: f.TaskComputer, MailProfile: f.TaskMailProfile, Ask: f.TaskAsk, Backup: f.TaskBackup, Capsule: f.TaskCapsule,
	}
	if f.Task.Keys == "" {
		state.Keys = translator.T("Off")
	}
	return state
}
