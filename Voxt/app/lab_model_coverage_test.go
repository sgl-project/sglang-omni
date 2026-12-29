package main

import (
	"slices"
	"strings"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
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

func TestLabSGLiveShowsTheSelectedModel(t *testing.T) {
	for _, test := range []struct {
		name  string
		model settings.TaskModel
		want  string
		note  string
	}{
		{
			name: "preset", model: fixtureClaude, want: "Anthropic · claude-opus-5-5",
			note: "Speech model: Not set up. LLM: Anthropic · claude-opus-5-5",
		},
		{
			name: "custom", model: settings.TaskModel{Provider: "custom", BaseURL: "https://models.example/v1", Model: "gpt-test"},
			want: "Custom (OpenAI-compatible) · gpt-test",
			note: "Speech model: Not set up. LLM: Custom (OpenAI-compatible) · gpt-test",
		},
		{
			name: "no selection", model: settings.TaskModel{}, want: "",
			note: "Speech model: Not set up. LLM: Not set up",
		},
	} {
		t.Run(test.name, func(t *testing.T) {
			a, _, _ := newTestApp(t)
			a.updateSettings(func(s *settings.Settings) { s.Features.SGLive.Model = test.model })
			lab := a.labModel()
			feature := lab.Features[viewFeatureIndex(*lab, labSGLive)]
			if feature.Models.LLM != test.want {
				t.Errorf("SGLive Lab model = %q, want %q", feature.Models.LLM, test.want)
			}
			if feature.Note != test.note {
				t.Errorf("SGLive note = %q, want %q", feature.Note, test.note)
			}
		})
	}
}

func viewFeatureIndex(view labViewState, feature string) int {
	return slices.IndexFunc(view.Features, func(row labFeatureViewState) bool { return row.Feature == feature })
}
