package main

import (
	"github.com/sgl-project/sglang-omni/Voxt/internal/hotkey"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/uitext"
)

type featureViewState struct {
	HideLab   bool                      `json:"hide_lab,omitempty"`
	Hints     bool                      `json:"hints,omitempty"`
	Feature   string                    `json:"feature"`
	Prefix    string                    `json:"prefix"`
	Title     string                    `json:"title"`
	Caption   string                    `json:"caption"`
	Shortcuts featureShortcutsViewState `json:"shortcuts"`
	Models    featureModelsViewState    `json:"models"`
	Prompt    featurePromptViewState    `json:"prompt"`
	Demo      featureDemoText           `json:"demo,omitzero"`
	// Customised is what Lab changed about its polish.
	Customised []featureCustomisedViewState `json:"customised,omitempty"`
	LabNote    string                       `json:"lab_note,omitempty"`
	KeyNotice  *keyNoticeViewState          `json:"key_notice,omitempty"`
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
		state.LabNote = translator.T("Your voice or selected text, in another language")
	case hotkey.Rewrite:
		state.Title = translator.X("voice feature", "Ask")
		state.Caption = translator.T("Select text and say what to change, or ask it to write")
		state.LabNote = translator.T("Say what to change in the selected text, or what to write")
	default:
		state.Caption = translator.T("Speak, and it’s typed where your cursor is")
		state.LabNote = translator.T("Your voice, typed where your cursor is")
	}
	return state
}

// featureCustomisedViewState is one thing Lab changed, and the layer of the
// instructions it is in ("" for a setting beside them).
type featureCustomisedViewState struct {
	Text  string `json:"text"`
	Layer string `json:"layer,omitempty"`
}
