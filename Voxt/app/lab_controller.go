package main

import (
	"fmt"

	"github.com/sgl-project/sglang-omni/Voxt/internal/hotkey"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/local"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

// labState is Lab's cached view state and its dialogs.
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
	names[labTasks] = labModels{ASR: names[hotkey.Transcribe].ASR, LLM: taskModelLabel(a.prefs.Features.TaskModel)}
	folder := homeShort(a.tasksDir(), a.homeDir)
	automatic := a.prefs
	automatic.Features.Transcribe.ASR, automatic.Features.Transcribe.LLM = "", ""
	asr, _ := chooseFeatureModel(automatic, a.installed(local.ASR), local.ASR, hotkey.Transcribe)
	llm, _ := chooseFeatureModel(automatic, a.installed(local.LLM), local.LLM, hotkey.Transcribe)
	byDefault := labModels{ASR: asr.Name, LLM: llm.Name}
	unused := a.speechContextUnused()
	key := fmt.Sprintf("%s|%t|%d|%d|%d|%v|%v|%s", i18n.Locale(), unused, a.settingsRevision, len(a.glossaryTerms), a.aeSaveSeq, names, byDefault, folder)
	if a.lab.viewKey != key || len(a.aeRules.Groups) == 0 {
		a.lab.view = buildLabViewState(i18n.CurrentTranslator(), labViewStateInput{Settings: a.prefs, Models: names, Default: byDefault, Words: len(a.glossaryTerms), Groups: a.aeRules.Groups, SpeechContextUnused: unused, TaskFolder: folder})
		a.lab.viewKey = key
	}
	return &a.lab.view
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

// openLabLayer goes from Settings to a layer of feature's instructions, and
// lights it up; the way back is to the same page of Settings.
func (a *app) openLabLayer(feature, layer string) {
	from := a.shownPath()
	a.lab.ui.goTo(feature, stepPolish)
	a.navigate("/lab-" + feature)
	a.lab.ui.flash = layer
	a.fromSettings = settingsReturn{at: a.router.Path(), path: from}
}

// settingsReturn is the page a link in Settings led to, and the one it was on.
type settingsReturn struct{ at, path string }

// labFeatureActions are a feature's Lab page's actions.
type labFeatureActions struct {
	featureActions
	lab *app
}

func (actions labFeatureActions) revertLabChange(id string) { actions.lab.revertLabChange(id) }
func (actions labFeatureActions) runLabTest(feature string) { actions.lab.runLabTest(feature) }
