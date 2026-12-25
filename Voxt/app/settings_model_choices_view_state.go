package main

import "slices"

// modelChoiceViewState is one feature's two models.
type modelChoiceViewState struct {
	Feature string                 `json:"feature"`
	ASR     featureSelectViewState `json:"asr"`
	LLM     featureSelectViewState `json:"llm"`
	// ASRLabel and LLMLabel name the menus for VoiceOver.
	ASRLabel string `json:"asr_label"`
	LLMLabel string `json:"llm_label"`
	// Problems are its models that need something: a download, a key.
	Problems []*featureModelStatusViewState `json:"problems,omitempty"`
}

// needsSomething reports whether the model is not simply ready.
func (state *featureModelStatusViewState) needsSomething() bool {
	if state.Service != nil {
		return state.Service.Status == remoteStatusWarning || state.Service.Status == remoteStatusDanger
	}
	return state.Progress != nil || state.Error != nil ||
		slices.ContainsFunc(state.Actions, func(action modelActionViewState) bool { return action.Kind == modelActionDownload })
}
