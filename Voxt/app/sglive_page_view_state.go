package main

import "github.com/sgl-project/sglang-omni/Voxt/internal/i18n"

// sglivePageViewState is the SGLive page.
type sglivePageViewState struct {
	Status string `json:"status"`
	Hint   string `json:"hint,omitempty"` // while nothing is wrong
	// Problem is what is in the way; Fix or PermissionURL leads to where it is solved.
	Problem       string                   `json:"problem,omitempty"`
	Fix           *sgliveActionButtonState `json:"fix,omitempty"`
	PermissionURL string                   `json:"permission_url,omitempty"`
	CanClose      bool                     `json:"can_close,omitempty"`
	// First is the main button while SGLive cannot open.
	First *sgliveActionButtonState `json:"first,omitempty"`

	Key         keyButtonViewState `json:"key"`
	KeysNote    string             `json:"keys_note,omitempty"`
	KeyProblems []string           `json:"key_problems,omitempty"`
	KeysDo      string             `json:"keys_do"`
	// StopKey, StopKeys and StopProblems are those of the settings.
	StopKey      keyButtonViewState `json:"stop_key"`
	StopKeys     string             `json:"stop_keys"`
	StopProblems []string           `json:"stop_problems,omitempty"`
	Model        string             `json:"model"`
	Examples     []string           `json:"examples"`
}

// sgliveActionButtonState is a button with the action of a notice.
type sgliveActionButtonState struct {
	Label  string `json:"label"`
	Action string `json:"action"`
}

// buildSGLivePageViewState shows the state of the settings and, before a start,
// the trouble that opening would run into.
func buildSGLivePageViewState(translator *i18n.Translator, set settingsSGLiveViewState, view sgliveView, trouble *sgliveTrouble) sglivePageViewState {
	state := sglivePageViewState{
		Status: set.Status, Problem: view.Problem, CanClose: set.CanClose,
		Key: set.Key, KeysNote: set.KeysNote, KeyProblems: set.Problems, KeysDo: set.KeysDo,
		StopKey: set.StopKey, StopKeys: set.StopKeys, StopProblems: set.StopProblems, Model: set.Model,
		Examples: []string{
			i18n.PlatformFor(translator, "“Open Safari and look up the weather in Paris.”", "“Open Edge and look up the weather in Paris.”"),
			translator.T("“Create a note with three ideas for dinner.”"),
			translator.T("“Open the newest PDF in my Downloads folder.”"),
		},
	}
	button := func(action string) *sgliveActionButtonState {
		return &sgliveActionButtonState{Label: noticeActionLabelFor(translator, action), Action: action}
	}
	switch {
	case !set.CanClose && trouble != nil:
		state.Problem, state.First = trouble.text, button(trouble.action)
		return state
	case set.Permission != nil:
		state.PermissionURL = set.Permission.Row.SettingsURL
	case view.Action != "" && view.Action != actionSGLiveAgain: // the main button starts it again
		state.Fix = button(view.Action)
	}
	if state.Problem != "" {
		return state
	}
	switch {
	case view.Phase == sgliveOpen && view.Mic:
		state.Hint = translator.T("Say what you want done. The bar shows what SGLive does.")
	case view.Phase == sgliveOpen:
		state.Hint = translator.T("Click the microphone on the bar to speak, or type there.")
	case view.Phase == sgliveClosed:
		state.Hint = translator.T("Opening it turns the microphone on. Speak at once, or type in the bar.")
	}
	return state
}
