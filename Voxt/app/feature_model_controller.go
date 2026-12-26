package main

import (
	"fmt"
	"slices"
	"strings"

	"github.com/sgl-project/sglang-omni/Voxt/internal/hotkey"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/local"
	"github.com/sgl-project/sglang-omni/Voxt/internal/models"
	"github.com/sgl-project/sglang-omni/Voxt/internal/providers"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

func (a *app) featureModelsModel(feature string) featureModelsViewState {
	readyASR := a.installed(local.ASR)
	readyLLM := local.ForFeature(a.installed(local.LLM), feature)
	shownASR := slices.DeleteFunc(slices.Clone(readyASR), func(model local.Model) bool { return a.modelHidden(model.ID) })
	f := featureOf(a.prefs, feature)
	input := featureModelsStateInput{
		Feature: feature, Settings: a.prefs, ReadyASR: readyASR, ShownASR: shownASR, ReadyLLM: readyLLM, Local: a.fui(feature),
		ASRStatus: a.featureModelStatus(local.ASR, feature, f.ASR), LLMStatus: a.featureModelStatus(local.LLM, feature, f.LLM),
		ModelDeciding: a.modelDeciding, Fallback: a.featureFallback(feature),
	}
	a.syncFeatureModelControls(input)
	return buildFeatureModelsViewState(i18n.CurrentTranslator(), input)
}

// featureFallback names the language model a session of feature asks next
// when the feature's own fails, "" for none.
func (a *app) featureFallback(feature string) string {
	chosen, ok := a.featureModel(local.LLM, feature)
	if !ok {
		return ""
	}
	ready := local.ForFeature(a.installed(local.LLM), feature)
	for _, id := range fallbackCandidates(featureKind(feature), a.prefs, ready, chosen.ID) {
		for _, model := range ready {
			if model.ID == id {
				return model.Name
			}
		}
	}
	return ""
}

// featureModelStatusKey changes when the models beside feature's pickers
// or the preview's glossary change (featurePageModel's cache).
func (a *app) featureModelStatusKey(feature string) string {
	f := featureOf(a.prefs, feature)
	key := fmt.Sprintf("%p/%d|%s", a.glossaryTerms, len(a.glossaryTerms), a.modelDeciding) + "|" + a.featureFallback(feature)
	for _, input := range []featureModelStatusInput{a.featureModelStatus(local.ASR, feature, f.ASR), a.featureModelStatus(local.LLM, feature, f.LLM)} {
		if input.Model != nil {
			key += fmt.Sprintf("|%s %+v%s", input.Model.ID, input.Status, input.PackLeft)
		}
		if input.Service != nil {
			key += fmt.Sprintf("|%+v", *input.Service)
		}
	}
	return key
}

// featureModelStatus is the model feature's picker of kind stands for:
// the one chosen (id), else the one Automatic uses, else the guide's
// recommended speech model (obSpeech, gated on the main language).
func (a *app) featureModelStatus(kind local.Kind, feature, id string) featureModelStatusInput {
	if id == "" {
		if model, ok := a.featureModel(kind, feature); ok {
			id = model.ID
		}
	}
	var packLeft string
	if kind == local.ASR {
		if _, ok := models.Lookup(id); !ok {
			_, configured := a.setupOf(kind, id)
			hasInstalledCatalogModel := slices.ContainsFunc(a.installed(local.ASR), func(installedModel local.Model) bool {
				_, ok := models.Lookup(installedModel.ID)
				return ok
			})
			if !configured && !hasInstalledCatalogModel {
				id = a.obSpeech()
				packLeft = a.obDownloadLeft()
			}
		}
	}
	if model, ok := models.Lookup(id); ok && local.Kind(model.Kind) == kind && !model.Retired {
		return featureModelStatusInput{Model: &model, Status: a.modelStatus[model.ID], PackLeft: packLeft}
	}
	setup, configured := a.setupOf(kind, id)
	if !configured {
		return featureModelStatusInput{}
	}
	test, hasTest := a.provTests[providers.Account(kind, id)]
	return featureModelStatusInput{Service: &remoteServiceStateInput{
		Service: lookupService(kind, id), Setup: setup, Configured: true, Missing: a.setupMissing(kind, setup), Test: test, HasTest: hasTest,
	}}
}

func modelOptions(ready, shown []local.Model) (options []string, automatic string) {
	return modelOptionsFor(i18n.CurrentTranslator(), ready, shown)
}

func modelOptionsFor(translator *i18n.Translator, ready, shown []local.Model) (options []string, automatic string) {
	automatic = translator.T("Automatic")
	if len(ready) > 0 {
		automatic = translator.T("Automatic (now: %s)", ready[0].Name)
	}
	options = []string{automatic}
	for _, model := range shown {
		options = append(options, model.Name)
	}
	return options, automatic
}

func automaticSpeechLabelFor(translator *i18n.Translator, prefs settings.Settings, installed []local.Model, feature string) string {
	// Resolve the menu's Automatic option even when an explicit model is selected.
	setFeatureModel(&prefs, local.ASR, feature, "")
	if model, ok := chooseFeatureModel(prefs, installed, local.ASR, feature); ok {
		return translator.T("Automatic (now: %s)", model.Name)
	}
	return translator.T("Automatic")
}

func modelLabel(ready []local.Model, id, automatic string) string {
	for _, model := range ready {
		if model.ID == id {
			return model.Name
		}
	}
	return automatic
}

func (a *app) syncFeatureModelControls(input featureModelsStateInput) {
	f := featureOf(input.Settings, input.Feature)
	optionsA, automaticA := modelOptions(input.ReadyASR, input.ShownASR)
	automaticA = automaticSpeechLabelFor(i18n.CurrentTranslator(), input.Settings, input.ReadyASR, input.Feature)
	optionsA[0] = automaticA
	optionsL, automaticL := modelOptions(input.ReadyLLM, input.ReadyLLM)
	seen := strings.Join([]string{f.ASR, f.LLM, strings.Join(optionsA, "\x00"), strings.Join(optionsL, "\x00")}, "\x01")
	local := input.Local
	if local.svcSeen == seen {
		return
	}
	local.svcSeen = seen
	local.asr = modelLabel(input.ReadyASR, f.ASR, automaticA)
	local.llm = modelLabel(input.ReadyLLM, f.LLM, automaticL)
}

func (a *app) featureEndWordModel(feature string) *featureEndWordViewState {
	if feature != hotkey.Transcribe {
		return nil
	}
	model, ok := a.featureModel(local.ASR, hotkey.Transcribe)
	input := featureEndWordStateInput{Current: a.prefs.Features.EndWord, Streaming: ok && model.Stream, Local: &a.fui(hotkey.Transcribe).endWord}
	return buildFeatureEndWordViewState(i18n.CurrentTranslator(), input)
}

// featurePackDownloads is the feature settings' actions: downloading the
// recommended speech model beside a feature's picker fetches its
// catalogue draft too, as the guide's pack does, so Faster transcription
// is on from the first download (#4069). Another model's download stays
// the model alone, as in the Speech models section.
type featurePackDownloads struct{ featureActions }

func (actions featurePackDownloads) downloadModel(id string) { actions.downloadModelPack(id) }

func (a *app) downloadModelPack(id string) {
	a.downloadModel(id)
	if id == a.obSpeech() {
		if mod, ok := models.Lookup(id); ok && mod.Draft != "" {
			a.downloadModel(mod.Draft)
		}
	}
}

func (a *app) openFeatureSpeechModels() {
	a.navigate(modelsPath)
}

func (a *app) openFeatureLanguageModels() {
	a.navigate(remotePath)
}

func (a *app) selectFeatureModel(feature, kind, id string) {
	modelKind := local.ASR
	if kind == "llm" {
		modelKind = local.LLM
	}
	a.updateSettings(func(settings *settings.Settings) {
		setFeatureModel(settings, modelKind, feature, id)
	})
}

func (a *app) setFeatureEnhance(on bool) {
	a.updateSettings(func(settings *settings.Settings) { settings.Features.Transcribe.Enhance = on })
}

func (a *app) setFeatureCleanup(on bool) {
	a.updateSettings(func(settings *settings.Settings) { settings.Features.Transcribe.Cleanup = on })
}

func (a *app) setFeatureStructure(on bool) {
	a.updateSettings(func(settings *settings.Settings) { settings.Features.Transcribe.Structure = on })
}

func (a *app) setFeatureCard(feature string, on bool) {
	a.updateSettings(func(settings *settings.Settings) { settings.Features.SetShowsCard(feature, on) })
}

func (a *app) setFeatureCleanWhen(when string) {
	a.updateSettings(func(settings *settings.Settings) { settings.Features.Transcribe.SetCleanWhen(when) })
}

func (a *app) setFeatureEndWord(word string) {
	a.setEndWord(normalizeFeatureEndWord(word))
}

func (a *app) setEndWord(word string) {
	a.updateSettings(func(settings *settings.Settings) {
		settings.Features.EndWord = word
	})
}
