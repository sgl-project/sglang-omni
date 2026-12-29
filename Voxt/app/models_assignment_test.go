package main

import (
	"context"
	"net/http"
	"os"
	"reflect"
	"slices"
	"strings"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/hotkey"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/local"
	"github.com/sgl-project/sglang-omni/Voxt/internal/models"
	"github.com/sgl-project/sglang-omni/Voxt/internal/providers"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// TestModelAssignmentPreservesOtherSettings: applying a model writes the
// checked features' model field and nothing else — prompts, switches,
// the Translate fallback and unchecked features stay as they were.
func TestModelAssignmentPreservesOtherSettings(t *testing.T) {
	for _, kind := range []local.Kind{local.ASR, local.LLM} {
		t.Run(string(kind), func(t *testing.T) {
			a, _, _ := newTestApp(t)
			readyModels(a)
			model := a.installed(kind)[0]
			a.updateSettings(func(s *settings.Settings) {
				s.Features.Transcribe.Enhance = false
				s.Features.Translate.Fallback = "keep-fallback"
				s.Features.Meeting.NoAutoSummary = true
				s.Features.Rewrite.Prompt = "keep-prompt"
			})
			before := a.settings.Get()
			a.openModelAssignment(string(kind), model.ID)
			a.modelsLocalUI.assign.selected = [5]bool{true, false, false, true}
			a.applyModelAssignment()
			want := before
			if kind == local.ASR {
				want.Features.Transcribe.ASR = model.ID
				want.Features.Meeting.ASR = model.ID
			} else {
				want.Features.Transcribe.LLM = model.ID
				want.Features.Meeting.LLM = model.ID
			}
			if got := a.settings.Get(); !reflect.DeepEqual(got, want) {
				t.Errorf("settings changed beyond the checked model fields:\ngot %+v\nwant %+v", got.Features, want.Features)
			}
			if a.modelsLocalUI.assign.open {
				t.Error("dialog stayed open after applying")
			}
		})
	}
}

func TestModelAssignmentOffersSGLiveOnlyForLLM(t *testing.T) {
	for _, tc := range []struct {
		kind local.Kind
		want bool
	}{{local.LLM, true}, {local.ASR, false}} {
		installed := []local.Model{{Kind: tc.kind, ID: "openai", Name: "OpenAI"}}
		state := buildModelAssignmentViewState(i18n.CurrentTranslator(), modelAssignmentStateInput{
			Kind: tc.kind, ID: "openai", Installed: installed, Settings: settings.Defaults(),
		})
		found := false
		for _, row := range state.Rows {
			if row.Key == hotkey.SGLive {
				found = true
			}
		}
		if found != tc.want {
			t.Errorf("%s dialog SGLive row = %v, want %v; rows %+v", tc.kind, found, tc.want, state.Rows)
		}
	}
}

// Applying an LLM service to SGLive is a model choice, so it must go
// through the same picture test as the SGLive settings page. The last
// selected row is SGLive after this change; indexing by length also makes
// this test fail (rather than fail to compile) with the fix reverted.
func TestModelAssignmentSGLiveUsesPictureGate(t *testing.T) {
	a, tt, _, _ := newSGLiveApp(t)
	pictureCalls := 0
	previousPictureTest := runPictureTest
	runPictureTest = func(context.Context, settings.Provider, string, *http.Client) providers.TestResult {
		pictureCalls++
		return providers.TestResult{}
	}
	t.Cleanup(func() { runPictureTest = previousPictureTest })
	a.local = readyLocal()
	a.local.(*fakeLocal).MoreLLM = []local.Model{{Kind: local.LLM, ID: "openai", Name: "OpenAI"}}
	a.openModelAssignment(string(local.LLM), "openai")
	for index := range a.modelsLocalUI.assign.selected {
		a.modelsLocalUI.assign.selected[index] = false
	}
	a.modelsLocalUI.assign.selected[len(a.modelsLocalUI.assign.selected)-1] = true
	a.applyModelAssignment()
	if pictureCalls != 1 {
		t.Fatalf("Apply bypassed the picture test: calls = %d", pictureCalls)
	}
	if got := a.prefs.Features.Meeting.LLM; got == "openai" {
		t.Fatal("the unchecked Meeting feature was changed")
	}
	check := a.pictureCheck
	if check == nil || check.model.Provider != "openai" || check.model.Model != "my-own-model" {
		t.Fatalf("Apply did not start the SGLive picture check: %+v", check)
	}
	frames(tt)
	want := settings.TaskModel{Provider: "openai", BaseURL: "https://api.openai.com/v1", Model: "my-own-model"}
	if got := a.prefs.Features.SGLive.Model; got != want {
		t.Fatalf("picture check did not save the chosen model: got %+v want %+v", got, want)
	}
	if got := a.prefs.Features.SGLive.ToldModel; got.Provider != "" {
		t.Fatalf("Apply changed screen-send consent: %+v", got)
	}
}

func TestModelAssignmentSGLiveUnsupportedServices(t *testing.T) {
	for _, tc := range []struct {
		name  string
		id    string
		setup func(*app)
	}{
		{name: "on-device", id: models.LLMFast, setup: func(a *app) {
			a.local = readyLocal()
			a.local.(*fakeLocal).MoreLLM = []local.Model{{Kind: local.LLM, ID: models.LLMFast, Name: "On-device LLM"}}
		}},
		{name: "codex", id: providers.ChatGPT, setup: func(a *app) {
			a.local = readyLocal()
			a.local.(*fakeLocal).MoreLLM = []local.Model{{Kind: local.LLM, ID: providers.ChatGPT, Name: "ChatGPT (Codex)"}}
			a.updateSettings(func(s *settings.Settings) { providers.Put(s, settings.Provider{ID: providers.ChatGPT}) })
			a.keyMasks[providers.Account(local.LLM, providers.ChatGPT)] = "masked"
		}},
		{name: "remote-http", id: "custom", setup: func(a *app) {
			a.local = readyLocal()
			a.local.(*fakeLocal).MoreLLM = []local.Model{{Kind: local.LLM, ID: "custom", Name: "Remote HTTP"}}
			a.updateSettings(func(s *settings.Settings) {
				providers.Put(s, settings.Provider{ID: "custom", Endpoint: "http://192.0.2.1/v1", Model: "test-model"})
			})
			a.keyMasks[providers.Account(local.LLM, "custom")] = "masked"
		}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			a, _, _ := newTestApp(t)
			tc.setup(a)
			a.openModelAssignment(string(local.LLM), tc.id)
			index := slices.Index(assignmentFeatures[:], hotkey.SGLive)
			if index < 0 {
				t.Fatal("no SGLive assignment row")
			}
			if a.modelsLocalUI.assign.selected[index] {
				t.Error("an unsupported SGLive model is preselected")
			}
			input := a.assignmentStateInput()
			if input == nil {
				t.Fatal("assignment did not open")
			}
			state := buildModelAssignmentViewState(i18n.CurrentTranslator(), *input)
			var row modelAssignmentRowViewState
			for _, candidate := range state.Rows {
				if candidate.Key == hotkey.SGLive {
					row = candidate
				}
			}
			if !row.Disabled || row.Note != i18n.T("This model does not support this feature.") {
				t.Errorf("unsupported SGLive row = disabled %v note %q", row.Disabled, row.Note)
			}

			// Even if the SGLive check is set programmatically, it must not
			// swallow the confirmation for the other feature that changed.
			for i := range a.modelsLocalUI.assign.selected {
				a.modelsLocalUI.assign.selected[i] = false
			}
			a.modelsLocalUI.assign.selected[1] = true // Translate
			a.modelsLocalUI.assign.selected[index] = true
			before := a.settings.Get()
			a.applyModelAssignment()
			after := a.settings.Get()
			if after.Features.Translate.LLM != tc.id {
				t.Errorf("Translate was not applied: %+v", after.Features.Translate)
			}
			if after.Features.SGLive.Model != before.Features.SGLive.Model {
				t.Errorf("unsupported SGLive model changed: before %+v after %+v", before.Features.SGLive.Model, after.Features.SGLive.Model)
			}
			if !slices.Contains(a.toasts, i18n.T("Model applied to selected features.")) {
				t.Errorf("other feature applied without its toast: %q", a.toasts)
			}
		})
	}
}

func TestModelAssignmentMeetingUsage(t *testing.T) {
	for _, kind := range []local.Kind{local.ASR, local.LLM} {
		t.Run(string(kind), func(t *testing.T) {
			installed := []local.Model{
				{Kind: kind, ID: "default", Name: "Default"},
				{Kind: kind, ID: "meeting-only", Name: "Meeting only"},
			}
			prefs := settings.Defaults()
			if kind == local.ASR {
				prefs.Features.Meeting.ASR = installed[1].ID
			} else {
				prefs.Features.Meeting.LLM = installed[1].ID
			}
			translator := i18n.CurrentTranslator()
			if got := modelsUsedBy(translator, prefs, installed, installed, kind, installed[1].ID); got != "Used by Meetings" {
				t.Fatalf("meeting-only model usage = %q", got)
			}
		})
	}
}

func TestModelAssignmentMeetingUnhidesSpeechModel(t *testing.T) {
	a, _, _ := newTestApp(t)
	seedModels(t, a, models.ASRFast, models.ASRAccurate)
	installed := a.installed(local.ASR)
	if len(installed) < 2 {
		t.Fatalf("need two speech models, got %v", installed)
	}
	model := installed[1]
	if got := a.usedBy(local.ASR, model.ID); got != "" {
		t.Fatalf("model already in use before assignment: %q", got)
	}
	a.updateSettings(func(s *settings.Settings) { s.Models.Hidden = []string{model.ID} })
	if !a.modelHidden(model.ID) {
		t.Fatal("unused model was not hidden before assignment")
	}
	a.openModelAssignment(string(local.ASR), model.ID)
	a.modelsLocalUI.assign.selected = [5]bool{false, false, false, true}
	a.applyModelAssignment()
	if a.prefs.Features.Meeting.ASR != model.ID {
		t.Fatal("meeting assignment was not saved")
	}
	if a.modelHidden(model.ID) {
		t.Fatal("a model assigned to Meetings is still hidden")
	}
	for _, option := range a.meetingSettingsModel().ASROptions {
		if option.Code == model.ID {
			return
		}
	}
	t.Fatal("the model assigned to Meetings is absent from the meeting picker")
}

// TestModelAssignmentSelectionAndRevalidation: unsupported features are
// neither preselected nor written, a model that went away is not
// applied, a missing id never opens the dialog, and explicit bindings
// win the preselection.
func TestModelAssignmentSelectionAndRevalidation(t *testing.T) {
	a, _, _ := newTestApp(t)
	readyModels(a)
	translateOnly := local.Model{Kind: local.LLM, ID: "translate-only", Name: "Translation only", Features: []string{hotkey.Translate}}
	fake := a.local.(*fakeLocal)
	fake.MoreLLM = []local.Model{translateOnly}
	a.openModelAssignment(string(local.LLM), translateOnly.ID)
	if a.modelsLocalUI.assign.selected != [5]bool{false, true, false, false} {
		t.Fatalf("unsupported features preselected: %v", a.modelsLocalUI.assign.selected)
	}
	before := a.settings.Get()
	a.modelsLocalUI.assign.selected = [5]bool{true, true, true, true}
	a.applyModelAssignment()
	want := before
	want.Features.Translate.LLM = translateOnly.ID
	if !reflect.DeepEqual(a.settings.Get(), want) {
		t.Error("unsupported features were written")
	}

	a.openModelAssignment(string(local.LLM), translateOnly.ID)
	fake.MoreLLM = nil
	before = a.settings.Get()
	a.applyModelAssignment()
	if !reflect.DeepEqual(a.settings.Get(), before) || !a.modelsLocalUI.assign.open {
		t.Error("a removed model was applied or the dialog closed")
	}

	a.modelsLocalUI.assign = modelAssignmentLocalUI{}
	a.openModelAssignment(string(local.LLM), "gone")
	if a.modelsLocalUI.assign.open {
		t.Error("a missing model opened the dialog through the automatic fallback")
	}

	asr := a.installed(local.ASR)[0]
	a.updateSettings(func(s *settings.Settings) { s.Features.Rewrite.ASR = asr.ID })
	a.openModelAssignment(string(local.ASR), asr.ID)
	if a.modelsLocalUI.assign.selected != [5]bool{false, false, true, false} {
		t.Errorf("explicit bindings not preselected: %v", a.modelsLocalUI.assign.selected)
	}
	before = a.settings.Get()
	a.modelsLocalUI.assign.selected = [5]bool{}
	a.applyModelAssignment()
	if !reflect.DeepEqual(a.settings.Get(), before) {
		t.Error("an empty selection changed settings")
	}
}

// TestModelAssignmentDialogShowsSavedModel: the dialog names the model
// each feature uses now, and a binding to a model that is gone shows its
// id as unavailable rather than the automatic choice.
func TestModelAssignmentDialogShowsSavedModel(t *testing.T) {
	a, _, tt := newTestApp(t)
	readyModels(a)
	tt.SetSize(windowWidth, 1000)
	a.navigate(modelsPath)
	model := a.installed(local.LLM)[0]
	a.openModelAssignment(string(local.LLM), model.ID)
	frames(tt)
	if !has(tt, "Apply to features") || !has(tt, "Current: Automatic (now: "+model.Name+")") {
		t.Fatalf("missing dialog or its saved model: %v", tt.Texts())
	}
	a.updateSettings(func(s *settings.Settings) { s.Features.Translate.LLM = "temporarily-unavailable" })
	frames(tt)
	if !has(tt, "Current: Unavailable: temporarily-unavailable") {
		t.Fatalf("a binding to a gone model shows as automatic: %v", tt.Texts())
	}
	useKeys(t, &memKeys{m: map[string]string{}})
	a.modelsLocalUI.assign = modelAssignmentLocalUI{}
	a.openModelAssignment(string(local.ASR), a.installed(local.ASR)[0].ID)
	a.updateSettings(func(s *settings.Settings) {
		s.Features.Transcribe.ASR = "openai"
		s.Features.Translate.ASR = "aliyun"
		s.Providers.ASR = []settings.Provider{{ID: "openai"}}
	})
	frames(tt)
	for _, want := range []string{"Current: Unavailable: OpenAI Transcribe, API key needed", "Current: Unavailable: " + lookupService(local.ASR, "aliyun").name + ", Not set up"} {
		if !has(tt, want) {
			t.Errorf("no %q: %v", want, tt.Texts())
		}
	}
}

func TestModelAssignmentBehaviorDoc(t *testing.T) {
	doc, err := os.ReadFile("docs/behavior.md")
	if err != nil {
		t.Fatal(err)
	}
	row := ""
	for _, line := range strings.Split(string(doc), "\n") {
		if strings.HasPrefix(line, "| 3.50 |") {
			row = line
			break
		}
	}
	if row == "" {
		t.Fatal("docs/behavior.md does not record model assignment")
	}
	for _, want := range []string{"models_assignment.go", "转录、翻译、改写和会议", "其他提示词、开关、翻译备用模型和未选功能不变", "使用关系判断包含会议", "不能隐藏", "TestModelAssignmentPreservesOtherSettings"} {
		if !strings.Contains(row, want) {
			t.Errorf("model assignment behavior row lacks %q", want)
		}
	}
}

// TestModelAssignmentRemoteCard: Apply to sits beside Test on a set-up
// remote card and applies that service to every feature the dialog
// checked, without opening the provider dialog.
func TestModelAssignmentRemoteCard(t *testing.T) {
	useKeys(t, &memKeys{m: map[string]string{}})
	a, _, tt := newTestApp(t)
	tt.SetSize(windowWidth, 1200)
	a.navigate(remotePath)
	frames(tt)
	scrollSettingsToText(tt, "DeepSeek")
	clickControl(t, tt, "DeepSeek")
	frames(tt)
	a.provDlg.key = "sk-test-assignment"
	click(t, tt, "Save")
	a.local = a.remote
	frames(tt)
	if !has(tt, "Apply to") {
		t.Fatalf("no Apply to on a set-up card: %q", tt.Texts())
	}
	anchor, _ := tt.Find("Find in settings")
	tt.Scroll(anchor.X+anchor.W/2, anchor.Y+anchor.H+100, 0, -10000)
	frames(tt)
	testBounds, testVisible := tt.Find("Test DeepSeek")
	applyBounds, applyVisible := tt.Find("Apply DeepSeek to features")
	if !testVisible || !applyVisible || testBounds.W <= 0 || applyBounds.W <= 0 || testBounds.H <= 0 || applyBounds.H <= 0 {
		t.Fatalf("card actions are not visible: test=%+v apply=%+v", testBounds, applyBounds)
	}
	if testBounds.Y != applyBounds.Y || testBounds.H != applyBounds.H {
		t.Errorf("card actions are not aligned: test=%+v apply=%+v", testBounds, applyBounds)
	}
	clickControl(t, tt, "Apply DeepSeek to features")
	if !a.modelsLocalUI.assign.open || a.provDlg.open {
		t.Fatalf("Apply to also opened the provider dialog: assignment=%v provider=%v", a.modelsLocalUI.assign.open, a.provDlg.open)
	}
	if !has(tt, "Apply to features") {
		t.Fatalf("no dialog: %v", tt.Texts())
	}
	before := a.settings.Get()
	click(t, tt, "Cancel")
	if a.modelsLocalUI.assign.open || !reflect.DeepEqual(a.settings.Get(), before) {
		t.Error("cancel changed settings or stayed open")
	}
	anchor, _ = tt.Find("Find in settings")
	tt.Scroll(anchor.X+anchor.W/2, anchor.Y+anchor.H+100, 0, -10000)
	frames(tt)
	clickControl(t, tt, "Apply DeepSeek to features")
	click(t, tt, "Apply model to Translate")
	click(t, tt, "Apply")
	want := before
	want.Features.Transcribe.LLM = "deepseek"
	want.Features.Rewrite.LLM = "deepseek"
	want.Features.Meeting.LLM = "deepseek"
	if !reflect.DeepEqual(a.settings.Get(), want) {
		t.Errorf("checked features not written: %+v", a.settings.Get().Features)
	}
	if a.provDlg.open {
		t.Error("the assignment opened the provider dialog")
	}
}

func TestUnavailableFeatureChoiceDoesNotFallBack(t *testing.T) {
	ready := []local.Model{{Kind: local.LLM, ID: "ready"}}
	prefs := settings.Defaults()
	prefs.Features.Rewrite.LLM = "gone"
	if selected, ok := chooseFeatureModel(prefs, ready, local.LLM, hotkey.Rewrite); ok || selected.ID != "" {
		t.Fatalf("Rewrite replaced an unavailable choice with %q", selected.ID)
	}
	if got := modelsUsedBy(i18n.CurrentTranslator(), prefs, nil, ready, local.LLM, "ready"); strings.Contains(got, "Rewrite") {
		t.Fatalf("ready model is shown as used by Rewrite: %q", got)
	}

	prefs.Features.Translate.LLM = "gone"
	prefs.Features.Translate.Fallback = "ready"
	if selected, ok := chooseFeatureModel(prefs, ready, local.LLM, hotkey.Translate); !ok || selected.ID != "ready" {
		t.Fatalf("Translate's explicit fallback = %q, %v", selected.ID, ok)
	}
	prefs.Features.Translate.Fallback = ""
	if selected, ok := chooseFeatureModel(prefs, ready, local.LLM, hotkey.Translate); ok || selected.ID != "" {
		t.Fatalf("Translate replaced an unavailable choice with %q", selected.ID)
	}
	prefs.Features.Rewrite.LLM = ""
	if selected, ok := chooseFeatureModel(prefs, ready, local.LLM, hotkey.Rewrite); !ok || selected.ID != "ready" {
		t.Fatalf("Automatic = %q, %v", selected.ID, ok)
	}

	speech := []local.Model{{Kind: local.ASR, ID: "ready-speech"}}
	prefs.Features.Rewrite.ASR = "gone-speech"
	if selected, ok := chooseFeatureModel(prefs, speech, local.ASR, hotkey.Rewrite); !ok || selected.ID != "ready-speech" {
		t.Fatalf("ASR did not use the ready speech model: %q, %v", selected.ID, ok)
	}
	// A remote speech service never stands in for a named speech model that
	// is not installed (Voxt transcribe and Home's readiness use this
	// choice): the audio would leave the computer. A named one is chosen.
	groq := local.Model{Kind: local.ASR, ID: providers.GroqASR}
	prefs.Features.Transcribe.ASR = models.ASRAccurate
	if selected, ok := chooseFeatureModel(prefs, []local.Model{groq}, local.ASR, hotkey.Transcribe); ok || selected.ID != "" {
		t.Fatalf("a missing on-device model was replaced by %q", selected.ID)
	}
	prefs.Features.Transcribe.ASR = providers.GroqASR
	if selected, ok := chooseFeatureModel(prefs, []local.Model{groq}, local.ASR, hotkey.Transcribe); !ok || selected.ID != providers.GroqASR {
		t.Fatalf("the named remote service: %q, %v", selected.ID, ok)
	}

	a, _, _ := newTestApp(t)
	readyModels(a)
	a.updateSettings(func(s *settings.Settings) { s.Features.Rewrite.LLM = "gone" })
	if notice := a.sessionBlocker(store.KindRewrite); notice == nil || notice.text != "No language model is set up." {
		t.Fatalf("Rewrite preflight = %+v", notice)
	}
	a.updateSettings(func(s *settings.Settings) {
		s.Features.Rewrite.ASR = "gone-speech"
		s.Features.Rewrite.LLM = ""
	})
	if notice := a.sessionBlocker(store.KindRewrite); notice != nil {
		t.Fatalf("an unavailable speech choice blocks a ready replacement: %+v", notice)
	}
}

// TestSetFeatureModelMeeting: Meetings has its own model, so setting it
// leaves Transcribe's alone.
func TestSetFeatureModelMeeting(t *testing.T) {
	var s settings.Settings
	setFeatureModel(&s, local.ASR, hotkey.Meeting, "speech")
	setFeatureModel(&s, local.LLM, hotkey.Meeting, "language")
	if s.Features.Meeting.ASR != "speech" || s.Features.Meeting.LLM != "language" {
		t.Errorf("Meetings got %q and %q", s.Features.Meeting.ASR, s.Features.Meeting.LLM)
	}
	if s.Features.Transcribe.ASR != "" || s.Features.Transcribe.LLM != "" {
		t.Errorf("Transcribe changed to %q and %q", s.Features.Transcribe.ASR, s.Features.Transcribe.LLM)
	}
}
