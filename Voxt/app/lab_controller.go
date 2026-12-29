package main

import (
	"fmt"

	"github.com/sgl-project/sglang-omni/Voxt/internal/hotkey"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/local"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

// labState is the instructions' cached view state and their dialogs.
type labState struct {
	view    labViewState
	viewKey string
	ui      labLocalUI
	// test is the test on testFeature's page (lab_try_controller.go).
	test        *llmDebugState
	testFeature string
}

func (a *app) labModel() *labViewState {
	names := map[string]labModels{}
	for _, feature := range []string{hotkey.Transcribe, hotkey.Translate, hotkey.Rewrite, hotkey.Meeting} {
		asr, _ := a.featureModel(local.ASR, feature)
		llm, _ := a.featureModel(local.LLM, feature)
		names[feature] = labModels{ASR: asr.Name, LLM: llm.Name}
	}
	names[settings.HideMeetings] = names[hotkey.Meeting]
	names[labNotes] = names[hotkey.Transcribe]
	names[labSGLive] = labModels{ASR: names[hotkey.Transcribe].ASR, LLM: a.sgliveLabModel()}
	names[labTasks] = labModels{ASR: names[hotkey.Transcribe].ASR, LLM: a.taskModelDisplayLabel(a.prefs.Features.TaskModel)}
	folder := homeShort(a.tasksDir(), a.homeDir)
	unused := a.speechContextUnused()
	words := dictionaryWordCount(a.prefs, a.glossaryTerms)
	key := fmt.Sprintf("%s|%t|%d|%d|%d|%v|%s", i18n.Locale(), unused, a.settingsRevision, words, a.aeSaveSeq, names, folder)
	if a.lab.viewKey != key || len(a.aeRules.Groups) == 0 {
		a.lab.view = buildLabViewState(i18n.CurrentTranslator(), labViewStateInput{Settings: a.prefs, Models: names, Words: words, Groups: a.aeRules.Groups, SpeechContextUnused: unused, TaskFolder: folder})
		a.lab.viewKey = key
	}
	return &a.lab.view
}

// sgliveLabModel uses the Apply to dialog's selection of SGLive's gateway
// model. SGLive has no Automatic choice: its recognizer is Transcribe's.
func (a *app) sgliveLabModel() string {
	id := a.prefs.Features.SGLive.Model.Provider
	if id == "" {
		return ""
	}
	input := modelAssignmentStateInput{
		Kind: local.LLM, Installed: a.installed(local.LLM), Settings: a.prefs,
		Unready: map[string]string{id: a.unreadyModelText(local.LLM, id)},
	}
	return assignmentCurrentLabel(i18n.CurrentTranslator(), input, hotkey.SGLive)
}

func (a *app) revertLabChange(id string) {
	switch id {
	case "rewrite.sessions":
		a.setSessionsOn(false)
	case "meetings.powersaving":
		a.setMeetingPowerSaving(false)
	default:
		a.updateSettings(func(s *settings.Settings) { revertLabChange(s, id) })
	}
	a.toast(i18n.T("Back to Voxt’s default"))
}
