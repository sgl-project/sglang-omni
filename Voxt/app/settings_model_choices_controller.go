package main

import (
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

// featureModelChoice is the models of feature, with what they still need.
func (a *app) featureModelChoice(feature string) modelChoiceViewState {
	models := a.featureModelsModel(feature)
	choice := modelChoiceViewState{Feature: feature, ASR: models.ASR, LLM: models.LLM, ASRLabel: models.ASRLabel, LLMLabel: models.LLMLabel}
	for _, status := range []*featureModelStatusViewState{models.ASRStatus, models.LLMStatus} {
		if status != nil && status.needsSomething() {
			choice.Problems = append(choice.Problems, status)
		}
	}
	return choice
}

func meetingModelChoice(meeting settingsMeetingViewState) modelChoiceViewState {
	menu := func(value string, disabled bool, options []settingsLanguageViewState) featureSelectViewState {
		state := featureSelectViewState{Value: value, Disabled: disabled}
		for _, option := range options {
			state.Options = append(state.Options, featureOptionViewState{Label: option.Label, Value: option.Code})
		}
		return state
	}
	llm := menu(meeting.LLMSelected, false, meeting.LLMOptions)
	llm.Note = i18n.T("Corrects each line, writes the summary, answers questions")
	asr := menu(meeting.ASRSelected, meeting.ASRDisabled, meeting.ASROptions)
	asr.Note = meeting.ASRNote
	return modelChoiceViewState{Feature: settings.HideMeetings, ASR: asr, LLM: llm,
		ASRLabel: i18n.T("Speech model for meetings"), LLMLabel: i18n.T("LLM service for meetings")}
}
