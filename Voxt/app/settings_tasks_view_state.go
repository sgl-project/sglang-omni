package main

import (
	"github.com/sgl-project/sglang-omni/Voxt/internal/hotkey"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/uitext"
)

type settingsTasksViewState struct {
	Address    string                      `json:"address,omitempty"`
	Model      string                      `json:"model,omitempty"`
	Models     []settingsLanguageViewState `json:"models,omitempty"`
	Busy       bool                        `json:"busy,omitempty"`
	Keys       string                      `json:"keys"` // as the list names it
	KeyOptions []notesKeyOptionViewState   `json:"key_options"`
	Problems   []string                    `json:"problems"` // of the shortcut
	Folder     string                      `json:"folder"`
	Ask        bool                        `json:"ask"`
	Backup     bool                        `json:"backup,omitempty"`
}

func buildSettingsTasksViewState(translator *i18n.Translator, f settings.Features, folder string) settingsTasksViewState {
	options := notesKeyOptionsFor(translator, f.Task.Keys)
	state := settingsTasksViewState{
		Keys: notesChordLabelFor(translator, f.Task.Keys), KeyOptions: options[:len(options)-1], // without Custom…
		Problems: uitext.HotkeyProblemsFor(translator, f, hotkey.Task)[0], Folder: folder, Ask: f.TaskAsk, Backup: f.TaskBackup,
	}
	if f.Task.Keys == "" {
		state.Keys = translator.T("Off")
	}
	return state
}
