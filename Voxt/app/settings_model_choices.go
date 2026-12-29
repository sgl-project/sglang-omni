package main

// The models a feature uses, in its section of Settings.

import (
	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
)

func modelGroup(c *ui.Context, choice modelChoiceViewState, actions featureActions) {
	settingGroup(c, i18n.T("Models"), func() {
		row := func(kind, title, label string, state *featureSelectViewState) {
			value := state.Value
			featureModelSelectRow(c, "choice-"+kind, title, label, &value, state, func(id string) {
				actions.selectFeatureModel(choice.Feature, kind, id)
			})
		}
		row("asr", i18n.T("Speech model"), choice.ASRLabel, &choice.ASR)
		row("llm", i18n.T("LLM service"), choice.LLMLabel, &choice.LLM)
		for _, status := range choice.Problems {
			featureModelStatus(c.Key("problem-"+status.Key), status, featurePackDownloads{actions})
		}
	})
}
