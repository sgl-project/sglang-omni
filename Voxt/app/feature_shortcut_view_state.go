package main

import (
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/uitext"
)

type featureShortcutsViewState struct {
	Prefix           string                         `json:"prefix"`
	NoTapNotice      string                         `json:"no_tap_notice"`
	HotkeysInstalled bool                           `json:"hotkeys_installed"`
	Rows             []settingsShortcutRowViewState `json:"rows,omitempty"`
	EndWord          *featureEndWordViewState       `json:"end_word,omitempty"`
}

type featureShortcutStateInput struct {
	Feature          string
	Features         settings.Features
	HotkeysInstalled bool
	Recording        keyRecording
	EndWord          *featureEndWordViewState
}

func buildFeatureShortcutsViewState(translator *i18n.Translator, input featureShortcutStateInput) featureShortcutsViewState {
	rows := buildSettingsShortcutRows(translator, input.Features, input.Feature, input.Recording)
	for i := range rows {
		rows[i].Title = translator.T("Shortcut")
		rows[i].Key.Label = rows[i].Title
	}
	return featureShortcutsViewState{
		Prefix: uitext.FeaturePrefix(input.Feature), HotkeysInstalled: input.HotkeysInstalled, EndWord: input.EndWord,
		Rows:        rows,
		NoTapNotice: translator.T("Without Accessibility, only shortcuts like %s work. fn, single modifiers, double taps and long presses need it.", uitext.HotkeyText("Control+Option+Space")),
	}
}
