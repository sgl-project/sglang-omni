package main

import (
	"slices"
	"strings"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/local"
	"github.com/sgl-project/sglang-omni/Voxt/internal/providers"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

// TestLabModelsCoverEverySidebarFeature keeps How it works in step with the
// feature catalog: a new feature cannot be left out of its model inventory.
func TestLabModelsCoverEverySidebarFeature(t *testing.T) {
	for _, group := range navGroups {
		if group.id != "Features" {
			continue
		}
		for _, page := range group.pages {
			feature := strings.TrimPrefix(page.path, "/")
			if !slices.Contains(labFeatures, feature) {
				t.Errorf("%s has no How it works model entry", feature)
			}
		}
	}
}

func TestLabFeatureModelsAreListed(t *testing.T) {
	translator := i18n.NewTranslator("en")
	models := map[string]labModels{}
	for _, feature := range labFeatures {
		models[feature] = labModels{ASR: "Speech for " + feature, LLM: "LLM for " + feature}
	}
	view := buildLabViewState(translator, labViewStateInput{Settings: settings.Defaults(), Models: models})
	for _, feature := range labFeatures {
		if viewFeatureIndex(view, feature) < 0 {
			t.Fatalf("%s is not listed", feature)
		}
		got := view.Features[viewFeatureIndex(view, feature)].Models
		if got != models[feature] {
			t.Errorf("%s models = %+v, want %+v", feature, got, models[feature])
		}
	}
}

func TestLabSGLiveShowsAnUnconfiguredModel(t *testing.T) {
	view := buildLabViewState(i18n.NewTranslator("en"), labViewStateInput{
		Settings: settings.Defaults(),
		Models:   map[string]labModels{labSGLive: {ASR: "Chosen speech"}},
	})
	feature := view.Features[viewFeatureIndex(view, labSGLive)]
	if !strings.Contains(feature.Note, "Speech model: Chosen speech") || !strings.Contains(feature.Note, "LLM: Not set up") {
		t.Fatalf("SGLive note = %q", feature.Note)
	}
}

func TestLabSGLiveUsesTheApplyToSelection(t *testing.T) {
	a, _, _ := newTestApp(t)
	models := readyLocal()
	models.MoreLLM = []local.Model{{Kind: local.LLM, ID: "custom", Name: "Chosen gateway model"}}
	a.local = models
	a.updateSettings(func(s *settings.Settings) {
		providers.Put(s, settings.Provider{ID: "custom", Endpoint: "https://models.example/v1", Model: "gpt-test"})
		s.Features.SGLive.Model = settings.TaskModel{Provider: "custom", BaseURL: "https://models.example/v1", Model: "gpt-test"}
	})
	a.keyMasks[providers.Account(local.LLM, "custom")] = "masked"
	if got := a.sgliveLabModel(); got != "Chosen gateway model" {
		t.Fatalf("SGLive Lab model = %q, want the Apply to selection", got)
	}
}

func viewFeatureIndex(view labViewState, feature string) int {
	return slices.IndexFunc(view.Features, func(row labFeatureViewState) bool { return row.Feature == feature })
}
