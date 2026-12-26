package main

import (
	"github.com/sgl-project/sglang-omni/Voxt/internal/hotkey"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/uitext"
)

type featureViewState struct {
	Hints     bool                      `json:"hints,omitempty"`
	Feature   string                    `json:"feature"`
	Prefix    string                    `json:"prefix"`
	Title     string                    `json:"title"`
	Caption   string                    `json:"caption"`
	Shortcuts featureShortcutsViewState `json:"shortcuts"`
	Models    featureModelsViewState    `json:"models"`
	Prompt    featurePromptViewState    `json:"prompt"`
	Demo      featureDemoText           `json:"demo,omitzero"`
	KeyNotice *keyNoticeViewState       `json:"key_notice,omitempty"`
}

type featurePageStateInput struct {
	Feature   string
	Shortcuts featureShortcutsViewState
	Models    featureModelsViewState
	Prompt    featurePromptViewState
	Demo      featureDemoText
}

func buildFeatureViewState(translator *i18n.Translator, input featurePageStateInput) featureViewState {
	state := featureViewState{
		Feature: input.Feature, Prefix: uitext.FeaturePrefix(input.Feature), Title: uitext.FeatureTitleFor(translator, input.Feature),
		Shortcuts: input.Shortcuts, Models: input.Models, Prompt: input.Prompt,
		Demo: input.Demo,
	}
	switch input.Feature {
	case hotkey.Translate:
		state.Caption = translator.T("Speak, or select text, and get it in another language")
	case hotkey.Rewrite:
		state.Title = translator.X("voice feature", "Ask")
		state.Caption = translator.T("Select text and say what to change, or ask it to write")
	default:
		state.Caption = translator.T("Speak, and it’s typed where your cursor is")
	}
	return state
}
