package main

import (
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

type settingsTasksViewState struct {
	Address string                      `json:"address,omitempty"`
	Model   string                      `json:"model,omitempty"`
	Models  []settingsLanguageViewState `json:"models,omitempty"`
	Busy    bool                        `json:"busy,omitempty"`
	Folder  string                      `json:"folder"`
	Ask     bool                        `json:"ask"`
	Capsule bool                        `json:"capsule,omitempty"`
	Backup  bool                        `json:"backup,omitempty"`
}

func buildSettingsTasksViewState(f settings.Features, folder string) settingsTasksViewState {
	return settingsTasksViewState{Folder: folder, Ask: f.TaskAsk, Backup: f.TaskBackup, Capsule: f.TaskCapsule}
}
