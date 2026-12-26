package main

import (
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// TestPageEntries: what each page must lead to is there with no data and
// with some. An early return for an empty page once took the personal
// dictionary with it.
func TestPageEntries(t *testing.T) {
	pages := []struct {
		path    string
		entries []string
	}{
		{"/dictionary", []string{"Words", "Personal dictionary"}},
		{"/lab", []string{"Dictionary", "Personal dictionary", "About the speech"}},
		{"/settings/transcribe", []string{"Speech model", "AI service", "Instructions, words and app rules"}},
		{"/settings/translate", []string{"Speech model", "AI service", "Instructions, words and app rules"}},
		{"/settings/rewrite", []string{"Speech model", "AI service", "Instructions, words and app rules"}},
		{"/settings/meetings", []string{"Speech model", "AI service"}},
		{"/lab-transcribe", []string{"Rules for Transcribe", "Dictionary", "Personal dictionary"}},
		{"/lab-translate", []string{"Rules for Translate", "Dictionary", "Personal dictionary"}},
		{"/lab-rewrite", []string{"Rules for Ask", "Dictionary", "Personal dictionary"}},
		{"/lab-meetings", []string{"Correction rules", "Dictionary", "Personal dictionary"}},
	}
	for _, filled := range []bool{false, true} {
		a, _, tt := newTestApp(t)
		tt.SetSize(windowWidth, 2400)
		if filled {
			seedTerms(t, a)
			a.loadDict()
			a.loadGlossaryTerms()
			a.updateSettings(func(s *settings.Settings) { s.Dictionary.Notes = "Write Roth, not Ross." })
		}
		for _, page := range pages {
			if len(page.path) > 5 && page.path[:5] == "/lab-" {
				a.lab.ui.goTo(page.path[5:], stepPolish)
			}
			a.navigate(page.path)
			frames(tt)
			for _, entry := range page.entries {
				if !has(tt, entry) {
					t.Errorf("%s, filled %t: no %q in %q", page.path, filled, entry, tt.Texts())
				}
			}
		}
	}
}

// TestDictionaryViews: the switch between the two dictionaries works on an
// empty page, and the empty page says when the personal one is in use.
func TestDictionaryViews(t *testing.T) {
	a, tt := dictTester(t)
	inUse := "Your personal dictionary is in use. Words you add here are used with it"
	if !has(tt, "No words yet") || has(tt, inUse) {
		t.Fatalf("empty: %q", firstTexts(tt))
	}
	clickControl(t, tt, "Personal dictionary")
	if a.dictUI.tab != dictNotesTab || !has(tt, "Add to the language model prompt") {
		t.Fatalf("not the personal dictionary: %q", firstTexts(tt))
	}
	a.updateSettings(func(s *settings.Settings) { s.Dictionary.Notes = "Write Roth, not Ross." })
	clickControl(t, tt, "Words")
	if a.dictUI.tab != dictTermsTab || !has(tt, inUse) {
		t.Errorf("empty with a personal dictionary: %q", firstTexts(tt))
	}
}

// TestDictionaryInUse: a Dictionary row in Lab is on while either dictionary
// is, and says which.
func TestDictionaryInUse(t *testing.T) {
	translator := i18n.CurrentTranslator()
	for _, test := range []struct {
		name           string
		enabled, gloss bool
		words          int
		notes, want    string
	}{
		{"nothing", true, true, 0, "", "None"},
		{"words", true, true, 2, "", "2 words"},
		{"both", true, true, 2, "Roth", "2 words and personal dictionary"},
		{"personal, no words", true, true, 0, "Roth", "Personal dictionary"},
		{"personal, words off", true, false, 2, "Roth", "Personal dictionary"},
		{"all off", false, true, 2, "Roth", "Off"},
	} {
		prefs := settings.Defaults()
		prefs.Dictionary.Enabled, prefs.Dictionary.Glossary, prefs.Dictionary.ASRHints, prefs.Dictionary.Notes = test.enabled, test.gloss, test.gloss, test.notes
		if got := buildLabViewState(translator, labViewStateInput{Settings: prefs, Words: test.words}).Words; got != test.want {
			t.Errorf("%s: Lab says %q, want %q", test.name, got, test.want)
		}
		terms := make([]store.Term, test.words)
		for i := range terms {
			terms[i] = store.Term{Term: "Voxt", Enabled: true}
		}
		want := test.want
		if want == "None" {
			want = "0 words"
		}
		for _, layer := range buildLabLayers(translator, labLayersInput{Settings: prefs, Feature: "transcribe", Terms: terms}) {
			if layer.ID == layerWords && layer.Value != want {
				t.Errorf("%s: the layer says %q, want %q", test.name, layer.Value, want)
			}
		}
	}
}
