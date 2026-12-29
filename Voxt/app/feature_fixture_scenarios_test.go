package main

import (
	"errors"
	"fmt"

	"github.com/sgl-project/sglang-omni/Voxt/internal/hotkey"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/local"
	"github.com/sgl-project/sglang-omni/Voxt/internal/models"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

type featureFixtureScenarioInput struct {
	Feature          string
	Settings         settings.Settings
	Local            featureUI
	ReadyASR         []local.Model
	ShownASR         []local.Model
	ReadyLLM         []local.Model
	HotkeysInstalled bool
	ASRStatus        featureModelStatusInput
	LLMStatus        featureModelStatusInput
}

func featureFixtureScenarios() []meetingFixtureScenario {
	var scenarios []meetingFixtureScenario
	add := func(name string, input featureFixtureScenarioInput) {
		scenarios = append(scenarios, meetingFixtureScenario{name: name, kind: "feature", feature: input})
	}
	add("feature-empty", featureFixtureEmptyInput())
	add("feature-normal", featureFixtureBaseInput(hotkey.Transcribe))
	for _, feature := range []string{hotkey.Transcribe, hotkey.Translate, hotkey.Rewrite} {
		add("feature-"+feature+"-normal", featureFixtureBaseInput(feature))
	}

	for size := range settings.CardSizeSteps {
		input := featureFixtureBaseInput(hotkey.Rewrite)
		input.Settings.Features.CardSizes = map[string]int{hotkey.Rewrite: size}
		add(fmt.Sprintf("feature-card-size-%d", size), input)
	}
	targetWarning := featureFixtureBaseInput(hotkey.Translate)
	targetWarning.Settings.Features.Translate.Prompt = "Translate Chinese into English."
	add("feature-translate-target-warning", targetWarning)
	enhanceOff := featureFixtureBaseInput(hotkey.Transcribe)
	enhanceOff.Settings.Features.Transcribe.Enhance = false
	add("feature-enhance-off", enhanceOff)

	noModels := featureFixtureBaseInput(hotkey.Transcribe)
	noModels.ReadyASR, noModels.ShownASR, noModels.ReadyLLM = nil, nil, nil
	add("feature-models-none", noModels)
	speechModel, _ := models.Lookup(models.ASRAccurate)
	modelDownload := featureFixtureBaseInput(hotkey.Transcribe)
	modelDownload.ASRStatus = featureModelStatusInput{Model: &speechModel}
	add("feature-model-download", modelDownload)
	modelDownloading := featureFixtureBaseInput(hotkey.Transcribe)
	modelDownloading.ASRStatus = featureModelStatusInput{Model: &speechModel, Status: models.Status{Downloading: true, Done: speechModel.Size() / 2, Total: speechModel.Size()}}
	add("feature-model-downloading", modelDownloading)
	modelInstalled := featureFixtureBaseInput(hotkey.Rewrite)
	modelInstalled.ASRStatus = featureModelStatusInput{Model: &speechModel, Status: models.Status{Installed: true}}
	add("feature-model-installed", modelInstalled)
	modelFailed := featureFixtureBaseInput(hotkey.Translate)
	modelFailed.ASRStatus = featureModelStatusInput{Model: &speechModel, Status: models.Status{Err: errors.New("fixture download failure")}}
	add("feature-model-download-error", modelFailed)
	remoteService := featureFixtureBaseInput(hotkey.Transcribe)
	setup := settings.Provider{ID: "ollama", Model: "qwen3:8b"}
	remoteService.LLMStatus = featureModelStatusInput{Service: &remoteServiceStateInput{Service: lookupService(local.LLM, "ollama"), Setup: setup, Configured: true}}
	add("feature-model-remote-service", remoteService)
	endWord := featureFixtureBaseInput(hotkey.Transcribe)
	endWord.Settings.Features.EndWord = "fixture ending phrase"
	add("feature-end-word-custom", endWord)
	noAccessibility := featureFixtureBaseInput(hotkey.Transcribe)
	noAccessibility.HotkeysInstalled = false
	add("feature-no-accessibility", noAccessibility)
	return scenarios
}

func featureFixtureBaseInput(feature string) featureFixtureScenarioInput {
	speech := local.Model{Kind: local.ASR, ID: "fixture-speech", Name: "Fixture speech model", Stream: true}
	language := local.Model{Kind: local.LLM, ID: "fixture-language", Name: "Fixture language model"}
	return featureFixtureScenarioInput{
		Feature: feature, Settings: settings.Defaults(), ReadyASR: []local.Model{speech}, ShownASR: []local.Model{speech}, ReadyLLM: []local.Model{language},
		HotkeysInstalled: true,
	}
}

func featureFixtureEmptyInput() featureFixtureScenarioInput {
	input := featureFixtureBaseInput(hotkey.Transcribe)
	input.ReadyASR, input.ShownASR, input.ReadyLLM = nil, nil, nil
	input.Settings.Features.Transcribe.Hotkeys = nil
	return input
}

func featureFixtureStreams(input featureFixtureScenarioInput) bool {
	configured := input.Settings.Features.Transcribe.ASR
	for _, model := range input.ReadyASR {
		if configured == "" || model.ID == configured {
			return model.Stream
		}
	}
	return false
}

func buildFeatureFixtureViewState(translator *i18n.Translator, input featureFixtureScenarioInput) featureViewState {
	local := input.Local
	feature := input.Feature
	var endWord *featureEndWordViewState
	if feature == hotkey.Transcribe {
		endWord = buildFeatureEndWordViewState(translator, featureEndWordStateInput{
			Current: input.Settings.Features.EndWord, Streaming: featureFixtureStreams(input), Local: &local.endWord,
		})
	}
	shortcuts := buildFeatureShortcutsViewState(translator, featureShortcutStateInput{
		Feature: feature, Features: input.Settings.Features, HotkeysInstalled: input.HotkeysInstalled, EndWord: endWord,
	})
	models := buildFeatureModelsViewState(translator, featureModelsStateInput{
		Feature: feature, Settings: input.Settings, ReadyASR: input.ReadyASR, ShownASR: input.ShownASR, ReadyLLM: input.ReadyLLM, Local: &local,
		ASRStatus: input.ASRStatus, LLMStatus: input.LLMStatus,
	})
	prompt := buildFeaturePromptViewState(translator, featurePromptStateInput{Feature: feature, Settings: input.Settings})
	return buildFeatureViewState(translator, featurePageStateInput{
		Feature: feature, Shortcuts: shortcuts, Models: models, Prompt: prompt,
	})
}
