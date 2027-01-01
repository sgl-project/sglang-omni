package main

import (
	"strings"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/hotkey"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

func TestFeatureViewStateUsesExplicitLocale(t *testing.T) {
	previousLocale := i18n.Locale()
	i18n.SetLocale("en")
	t.Cleanup(func() { i18n.SetLocale(previousLocale) })
	input := featureFixtureBaseInput(hotkey.Transcribe)
	state := buildFeatureFixtureViewState(i18n.NewTranslator("zh-Hans"), input)
	if state.Title != "转录" {
		t.Errorf("title %q", state.Title)
	}
	if got := state.Models.ASR.Options[0].Label; got != "自动（现在用：Fixture speech model）" {
		t.Errorf("automatic model label %q", got)
	}
	if got := promptBuiltinFor(input.Settings, input.Feature, i18n.NewTranslator("zh-Hans")); !strings.Contains(got, "你是语音输入应用 VoxtNew 的听写整理器") {
		t.Errorf("prompt locale %q", got)
	}
}

func TestFeatureFixtureCoverage(t *testing.T) {
	for _, locale := range i18n.Supported() {
		checkFeatureFixtureValues(t, locale, readMeetingFixtures(t, locale))
	}
}

func checkFeatureFixtureValues(t *testing.T, locale string, fixtures map[string]meetingFixtureState) {
	t.Helper()
	for _, name := range []string{"feature-empty", "feature-normal"} {
		if _, ok := fixtures[name]; !ok {
			t.Errorf("%s: missing required feature fixture %s", locale, name)
		}
	}
	features := map[string]bool{}
	cardSizes := map[int]bool{}
	streaming := map[string]bool{}
	for _, scenario := range meetingFixtureScenarios() {
		if scenario.kind == "feature" {
			streaming[scenario.name] = featureFixtureStreams(scenario.feature)
		}
	}
	for name, fixture := range fixtures {
		feature := fixture.Feature
		if feature == nil {
			continue
		}
		features[feature.Feature] = true
		cardSizes[feature.Prompt.Card.Size] = true
		if feature.Feature == hotkey.Transcribe && streaming[name] != (feature.Shortcuts.EndWord != nil) {
			t.Errorf("%s/%s: end word visibility does not match the selected model", locale, name)
		}
	}
	assertMeetingFixtureSet(t, locale+" feature names", map[string]bool{hotkey.Transcribe: true, hotkey.Translate: true, hotkey.Rewrite: true}, features)
	for size := range settings.CardSizeSteps {
		if !cardSizes[size] {
			t.Errorf("%s: missing card size %d", locale, size)
		}
	}
}

// TestFeatureCleanWhenChoices: the Transcribe page offers the three times
// to clean up, each with its note, with the stored one chosen; an old
// document's cleanAfterStop shows as After you stop.
func TestFeatureCleanWhenChoices(t *testing.T) {
	translator := i18n.NewTranslator("en")
	labels := map[string]string{
		settings.CleanAhead: "Fastest", settings.CleanTurns: "Balanced", settings.CleanAtStop: "After you stop",
	}
	for _, test := range []struct {
		name string
		set  func(*settings.Transcribe)
		want string
	}{
		{"default", func(*settings.Transcribe) {}, settings.CleanAhead},
		{"by sentence", func(tr *settings.Transcribe) { tr.SetCleanWhen(settings.CleanTurns) }, settings.CleanTurns},
		{"old clean after stop", func(tr *settings.Transcribe) { tr.CleanAfterStop = true }, settings.CleanAtStop},
	} {
		t.Run(test.name, func(t *testing.T) {
			s := settings.Defaults()
			test.set(&s.Features.Transcribe)
			when := buildFeatureModelsViewState(translator, featureModelsStateInput{Feature: hotkey.Transcribe, Settings: s}).Cleanup.When
			if len(when.Options) != 3 {
				t.Fatalf("options %+v", when.Options)
			}
			for _, option := range when.Options {
				if option.Label != labels[option.Value] || option.Note == "" {
					t.Errorf("option %+v", option)
				}
			}
			if when.Value != labels[test.want] {
				t.Errorf("chosen %q, want %q", when.Value, labels[test.want])
			}
		})
	}
}
