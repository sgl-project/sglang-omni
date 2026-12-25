package main

import (
	"fmt"

	"github.com/sgl-project/sglang-omni/Voxt/internal/hotkey"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/local"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

type transcribeState struct {
	features        map[string]*featureUI
	featureRevision uint64
	lab             labState
	views           map[string]featureViewState
	viewKeys        map[string]featureViewCacheKey
}

type featureViewCacheKey struct {
	revision         uint64
	feature          string
	locale           string
	models           string
	modelStatus      string // the pickers' models beside them, and the glossary
	local            string
	usedBy           string
	settingsOpen     bool
	hotkeysInstalled bool
	helperRecords    bool
	week, rules      int
}

func (a *app) fui(feature string) *featureUI {
	if a.features == nil {
		a.features = map[string]*featureUI{}
	}
	local := a.features[feature]
	if local == nil {
		local = &featureUI{}
		a.features[feature] = local
	}
	return local
}

func featureKind(feature string) store.Kind {
	switch feature {
	case hotkey.Translate:
		return store.KindTranslate
	case hotkey.Rewrite:
		return store.KindRewrite
	}
	return store.KindTranscribe
}

func (a *app) featurePageModel(feature string) featureViewState {
	localUI := a.fui(feature)
	readyASR := a.installed(local.ASR)
	readyLLM := a.installed(local.LLM)
	key := featureViewCacheKey{
		revision: a.featureRevision, feature: feature, locale: i18n.Locale(),
		models: fmt.Sprintf("%#v|%#v", readyASR, readyLLM), local: fmt.Sprintf("%#v", *localUI),
		modelStatus:  a.featureModelStatusKey(feature),
		settingsOpen: a.settingsOpen, hotkeysInstalled: a.hotkeys.Installed, rules: a.aeSaveSeq,
	}
	if a.viewKeys[feature] == key {
		return a.views[feature]
	}
	state := buildFeatureViewState(i18n.CurrentTranslator(), featurePageStateInput{
		Feature:   feature,
		Shortcuts: buildFeatureShortcutsViewState(i18n.CurrentTranslator(), feature, a.hotkeys.Installed, a.featureEndWordModel(feature)), Models: a.featureModelsModel(feature), Prompt: a.featurePromptModel(feature),
		Demo: buildFeatureDemo(i18n.CurrentTranslator(), feature, session.TranslateTarget(a.prefs, i18n.Locale(), ""), a.prefs.Features.Transcribe.Enhance && len(readyLLM) > 0),
	})
	if feature == hotkey.Transcribe && !a.prefs.Appearance.HideLab {
		state.Customised = buildFeatureCustomised(i18n.CurrentTranslator(), a.prefs, a.aeRules.Groups, a.promptBuiltin(feature))
	}
	state.HideLab = a.prefs.Appearance.HideLab
	state.Hints = a.prefs.Dictionary.ASRHints
	if a.views == nil {
		a.views = map[string]featureViewState{}
		a.viewKeys = map[string]featureViewCacheKey{}
	}
	a.views[feature], a.viewKeys[feature] = state, key
	return state
}

func (a *app) openFeaturePermissions() { a.openShortcutPermissions() }
