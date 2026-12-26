package main

import (
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/uitext"
)

type featureShortcutsViewState struct {
	Prefix           string                   `json:"prefix"`
	NoTapNotice      string                   `json:"no_tap_notice"`
	HotkeysInstalled bool                     `json:"hotkeys_installed"`
	EndWord          *featureEndWordViewState `json:"end_word,omitempty"`
}

func buildFeatureShortcutsViewState(translator *i18n.Translator, feature string, hotkeysInstalled bool, endWord *featureEndWordViewState) featureShortcutsViewState {
	return featureShortcutsViewState{
		Prefix: uitext.FeaturePrefix(feature), HotkeysInstalled: hotkeysInstalled, EndWord: endWord,
		NoTapNotice: translator.T("Without Accessibility, only shortcuts like %s work. fn, single modifiers, double taps and long presses need it.", uitext.HotkeyText("Control+Option+Space")),
	}
}
