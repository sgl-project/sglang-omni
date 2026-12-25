package main

import (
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
	if unsent != 4 { // the clean-up rules, the user's own, the app rule, the words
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
		if !hasExact(tt, mark) || !strings.Contains(request(), mark) {
			t.Errorf("%s does not show, or is not sent", mark)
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
