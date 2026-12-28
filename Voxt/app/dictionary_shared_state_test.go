package main

import (
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// TestLabDictionaryCountsOnlyEnabledTerms: the Settings count and the cached
// view state follow a term's own switch, not just the number of rows.
func TestLabDictionaryCountsOnlyEnabledTerms(t *testing.T) {
	a, _, _ := newTestApp(t)
	a.glossaryTerms = []store.Term{{Term: "Voxt", Enabled: true}}
	if got := a.labModel().Words; got != "1 word" {
		t.Fatalf("enabled term: %q", got)
	}

	// The same reload length must still invalidate the labels.
	a.glossaryTerms[0].Enabled = false
	if got := a.labModel().Words; got != "None" {
		t.Errorf("disabled term: %q, want None", got)
	}

	// Speech hints use enabled terms even when the language-model glossary is off.
	a.updateSettings(func(s *settings.Settings) {
		s.Dictionary.Glossary, s.Dictionary.ASRHints = false, true
	})
	a.glossaryTerms[0].Enabled = true
	if got := a.labModel().Words; got != "1 word" {
		t.Errorf("hints only: %q, want 1 word", got)
	}
	a.glossaryTerms[0].Enabled = false
	if got := a.labModel().Words; got != "None" {
		t.Errorf("hints only, disabled term: %q, want None", got)
	}
}

// TestLabLayerSkipsDisabledTerms: a disabled row is not a word in the prompt.
func TestLabLayerSkipsDisabledTerms(t *testing.T) {
	prefs := settings.Defaults()
	layers := buildLabLayers(i18n.CurrentTranslator(), labLayersInput{
		Settings: prefs, Feature: labTranscribe,
		Terms: []store.Term{{Term: "Off", Enabled: false}},
	})
	for _, layer := range layers {
		if layer.ID != layerWords {
			continue
		}
		if layer.Value != "0 words" || !layer.Unsent {
			t.Errorf("disabled terms: %+v", layer)
		}
		return
	}
	t.Fatal("no dictionary layer")
}

// TestLabHintsFollowDictionarySwitch: both dictionary entry points honor the
// same global enabled state.
func TestLabHintsFollowDictionarySwitch(t *testing.T) {
	a, tt := pageTester(t, "/settings/transcribe")
	a.updateSettings(func(s *settings.Settings) {
		s.Dictionary.Enabled, s.Dictionary.ASRHints = false, true
	})
	frames(tt)
	const hints = "Let speech recognition use your dictionary terms"
	if err := tt.ClickControl(hints); err == nil {
		t.Error("the Lab switch accepted a change while the dictionary was off")
	}
	if !a.prefs.Dictionary.ASRHints {
		t.Error("the disabled Lab switch changed the shared preference")
	}

	a.updateSettings(func(s *settings.Settings) {
		s.Dictionary.Enabled, s.Dictionary.ASRHints = true, false
	})
	clickControl(t, tt, hints)
	if !a.prefs.Dictionary.ASRHints {
		t.Error("the enabled Lab switch did not change the shared preference")
	}
}
