package main

import (
	"fmt"
	"reflect"
	"strings"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/appctx"
	"github.com/sgl-project/sglang-omni/Voxt/internal/compose"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// TestLabFullTextIsWhatIsSent: a layer that is off or empty is in the list
// with its state, and in neither the full text nor the request.
func TestLabFullTextIsWhatIsSent(t *testing.T) {
	a, _, tt := newTestApp(t)
	tt.SetSize(windowWidth, 2400)
	a.updateSettings(func(s *settings.Settings) {
		s.Features.Transcribe.Cleanup, s.Dictionary.Notes, s.AppEnhancement.Enabled = false, "", true
	})
	group := appctx.NewGroup("g1", "Chat")
	group.Enabled, group.Features.Transcribe, group.Prompt = true, true, "MY-APP-RULE"
	a.setRules(appctx.Rules{Groups: []appctx.Group{group}})
	a.glossaryTerms = nil
	a.navigate("/lab-transcribe")
	frames(tt)
	click(t, tt, "Show the full text")
	frames(tt)
	u := a.labTestFor("transcribe")
	request := func() string {
		t.Helper()
		out, err := compose.Build(a.labTestInput("transcribe", u))
		if err != nil {
			t.Fatal(err)
		}
		return out.System + out.User
	}
	unsent := 0
	for _, layer := range a.labTestModel("transcribe").Layers {
		if !layer.Unsent {
			continue
		}
		unsent++
		if hasExact(tt, layer.Text) || strings.Contains(request(), layer.Text) {
			t.Errorf("%s is off or empty, and shows or is sent: %q", layer.ID, layer.Text)
		}
		if !has(tt, layer.Title) {
			t.Errorf("%s is not in the list", layer.ID)
		}
	}
	if unsent != 3 { // the clean-up rules, both dictionaries, the app rule
		t.Errorf("%d layers are not sent", unsent)
	}

	a.updateSettings(func(s *settings.Settings) {
		s.Features.Transcribe.Cleanup, s.Dictionary.Notes = true, "MY-NOTES"
	})
	a.glossaryTerms = []store.Term{{Term: "MY-WORD", Enabled: true}}
	u.preset = "Chat"
	frames(tt)
	for _, layer := range a.labTestModel("transcribe").Layers {
		if layer.Unsent {
			t.Errorf("%s is on and filled, and marked as not sent", layer.ID)
		}
	}
	for _, mark := range []string{"MY-NOTES", "MY-WORD", "MY-APP-RULE"} {
		if !has(tt, mark) || !strings.Contains(request(), mark) {
			t.Errorf("%s does not show, or is not sent", mark)
		}
	}
}

// TestLabOneDictionary: every feature has both dictionaries in one layer,
// whichever of them is in use, and lists its layers in the order sent.
func TestLabOneDictionary(t *testing.T) {
	a, _, _ := newTestApp(t)
	group := appctx.NewGroup("g1", "Chat")
	group.Enabled, group.Prompt = true, "MY-APP-RULE"
	group.Features.Transcribe, group.Features.Translate, group.Features.Rewrite = true, true, true
	a.setRules(appctx.Rules{Groups: []appctx.Group{group}})
	a.glossaryTerms = []store.Term{{Term: "MY-WORD", Enabled: true}}
	for _, test := range []struct {
		notes string
		words bool
		want  string
	}{{"MY-NOTES", true, "MY-NOTES\n\nMY-WORD"}, {"MY-NOTES", false, "MY-NOTES"}, {"", true, "MY-WORD"}, {"", false, ""}} {
		a.updateSettings(func(s *settings.Settings) {
			s.AppEnhancement.Enabled, s.Dictionary.Notes, s.Dictionary.Glossary = true, test.notes, test.words
		})
		for _, feature := range []string{"transcribe", "translate", "rewrite", labCorrection} {
			u := a.labTestFor(feature)
			a.labTestModel(feature)
			u.preset, u.input = "Chat", "write MY-WORD"
			var dictionary []labLayerViewState
			for _, layer := range a.labTestModel(feature).Layers {
				if strings.Contains(layer.Title, "ictionary") {
					dictionary = append(dictionary, layer)
				}
			}
			if len(dictionary) != 1 || dictionary[0].Unsent != (test.want == "") || test.want != "" && dictionary[0].Text != test.want {
				t.Errorf("%s: dictionary %+v, want %q", feature, dictionary, test.want)
			}
			if feature == labCorrection || test.want != "MY-NOTES\n\nMY-WORD" {
				continue
			}
			out, err := compose.Build(a.labTestInput(feature, u))
			if err != nil {
				t.Fatal(err)
			}
			last := -1
			for _, mark := range []string{"MY-NOTES", "MY-WORD", "MY-APP-RULE"} {
				at := strings.Index(out.System, mark)
				if at <= last {
					t.Errorf("%s: %s is not sent in the order shown:\n%s", feature, mark, out.System)
				}
				last = at
			}
		}
	}
}

// TestLabCountsTheLayersSent: the chain counts the layers that are sent, not
// those the list marks as off or empty.
func TestLabCountsTheLayersSent(t *testing.T) {
	a, _, _ := newTestApp(t)
	for feature, list := range map[string]string{labTranscribe: labTranscribe, "translate": "translate", labAsk: labAsk, labMeeting: labCorrection} {
		sent := 0
		for _, layer := range a.labTestModel(list).Layers {
			if !layer.Unsent {
				sent++
			}
		}
		want := fmt.Sprintf("%d layers sent", sent)
		steps := labSteps(i18n.NewTranslator("en"), labViewStateInput{Settings: a.prefs}, feature, nil)
		if steps[1].Note != want {
			t.Errorf("%s: the chain says %q, the list has %s", feature, steps[1].Note, want)
		}
	}
}

// TestLabPictureShowsModelsInUse: the picture has the chosen models, by
// feature when they differ.
func TestLabPictureShowsModelsInUse(t *testing.T) {
	translator := i18n.NewTranslator("en")
	prefs := settings.Defaults()
	models := map[string]labModels{}
	for _, page := range labFeaturePages {
		models[strings.TrimPrefix(page.path, "/lab-")] = labModels{ASR: "Chosen ASR (8bit)", LLM: "Chosen LLM"}
	}
	view := buildLabViewState(translator, labViewStateInput{Settings: prefs, Models: models})
	if want := []labModelUse{{Name: "Chosen ASR"}}; !reflect.DeepEqual(view.Hears, want) {
		t.Errorf("hears %+v", view.Hears)
	}
	if want := []labModelUse{{Name: "Chosen LLM"}}; !reflect.DeepEqual(view.Polishes, want) {
		t.Errorf("polishes %+v", view.Polishes)
	}
	models["translate"] = labModels{ASR: "Chosen ASR (8bit)", LLM: "Another LLM"}
	view = buildLabViewState(translator, labViewStateInput{Settings: prefs, Models: models})
	if len(view.Hears) != 1 || len(view.Polishes) != 2 || view.Polishes[1] != (labModelUse{Name: "Another LLM", Features: "Translate"}) ||
		!strings.Contains(view.Polishes[0].Features, "Transcribe") {
		t.Errorf("hears %+v, polishes %+v", view.Hears, view.Polishes)
	}
	prefs.Features.Transcribe.Enhance = false
	view = buildLabViewState(translator, labViewStateInput{Settings: prefs, Models: models})
	if strings.Contains(view.Polishes[0].Features+view.Polishes[1].Features, "Transcribe") {
		t.Errorf("Transcribe polishes nothing, but the picture has it: %+v", view.Polishes)
	}
}
