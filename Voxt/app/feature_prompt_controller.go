package main

import (
	"cmp"
	"context"
	"strings"
	"time"

	"github.com/egoist/mygo"
	"github.com/egoist/mygo/transfer"
	"github.com/sgl-project/sglang-omni/Voxt/internal/compose"
	"github.com/sgl-project/sglang-omni/Voxt/internal/hotkey"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

const targetVar = "{{TARGET_LANGUAGE}}"
const promptSaveDelay = 800 * time.Millisecond

func (a *app) featurePromptModel(feature string) featurePromptViewState {
	return buildFeaturePromptViewState(i18n.CurrentTranslator(), featurePromptStateInput{Feature: feature, Settings: a.prefs})
}

// loadGlossaryTerms reads the whole dictionary for the feature pages'
// prompt preview (a session reads the terms itself); only the last read
// lands.
func (a *app) loadGlossaryTerms() {
	a.glossaryReads++
	read := a.glossaryReads
	repo := a.lib.store.Dictionary()
	a.async(func() {
		ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
		defer cancel()
		terms, err := repo.List(ctx, "")
		a.post(func() {
			if read != a.glossaryReads || err != nil {
				return
			}
			a.glossaryTerms = terms
		})
	})
}

// composedPreview is what a session would send with the settings (composedPreviewFor).
func (a *app) composedPreview(feature string) (compose.Output, error) {
	return composedPreviewFor(a.prefs, feature, a.ownOrBuiltin(feature), a.glossaryTerms, i18n.CurrentTranslator())
}

// previewInput is the preview's input before the dictionary is added.
func (a *app) previewInput(feature string) compose.Input {
	return previewInputFor(a.prefs, feature, a.ownOrBuiltin(feature), i18n.CurrentTranslator())
}

func promptOf(settingsValue settings.Settings, feature string) string {
	return featureOf(settingsValue, feature).Prompt
}

func (a *app) promptBuiltin(feature string) string {
	return promptBuiltinFor(a.prefs, feature, i18n.CurrentTranslator())
}

// ownOrBuiltin is feature's rules: the user's, or Voxt's.
func (a *app) ownOrBuiltin(feature string) string {
	return cmp.Or(promptOf(a.prefs, feature), a.promptBuiltin(feature))
}

// savePrompt saves feature's rules; Voxt's own are no rules of the user's.
func (a *app) savePrompt(feature, value string) {
	if strings.TrimSpace(value) == "" || strings.TrimSpace(value) == strings.TrimSpace(a.promptBuiltin(feature)) {
		value = ""
	}
	if value == promptOf(a.prefs, feature) {
		return
	}
	a.updateSettings(func(settingsValue *settings.Settings) { featurePart(settingsValue, feature).Prompt = value })
}

func (a *app) addFeatureTargetVariable() {
	own := strings.TrimRight(a.ownOrBuiltin(hotkey.Translate), "\n")
	a.savePrompt(hotkey.Translate, own+"\n\n"+i18n.T("Translate the text into {{TARGET_LANGUAGE}}."))
}

func (a *app) selectFeatureTarget(code string) {
	a.updateSettings(func(settingsValue *settings.Settings) {
		settingsValue.Features.Translate.Target = code
	})
}

func (a *app) copyFeatureText(text string) {
	if a.copyText != nil {
		_ = a.copyText(text)
	} else {
		_ = mygo.Clipboard.Write(transfer.TextData(text))
	}
	a.toast(i18n.T("Copied"))
}
