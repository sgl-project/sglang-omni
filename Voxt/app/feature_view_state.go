package main

import (
	"slices"
	"strings"

	"github.com/sgl-project/sglang-omni/Voxt/internal/hotkey"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/local"
	"github.com/sgl-project/sglang-omni/Voxt/internal/models"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/uitext"
)

type featureOptionViewState struct {
	Label  string `json:"label"`
	Value  string `json:"value"`
	Custom bool   `json:"custom"`
	// Note is a line on what the option costs and gives, shown under the
	// row while it is chosen.
	Note string `json:"note,omitempty"`
	// Short names it in the Transcribe page's picture: "Fastest".
	Short string `json:"short,omitempty"`
	// Effects: what choosing it does, from the clean-up evaluation (the
	// Transcribe page's picture lists them under it).
	Effects []string `json:"effects,omitempty"`
}

type featureSelectViewState struct {
	Value    string                   `json:"value"`
	Options  []featureOptionViewState `json:"options"`
	Disabled bool                     `json:"disabled"`
}

type featureModelNoticeViewState struct {
	Key         string `json:"key"`
	Text        string `json:"text"`
	Warning     bool   `json:"warning"`
	Action      string `json:"action"`
	ActionLabel string `json:"action_label"`
}

type featureCleanupViewState struct {
	Enhance     bool                   `json:"enhance"`
	Cleanup     bool                   `json:"cleanup"`
	Structure   bool                   `json:"structure"`
	Punctuation featureSelectViewState `json:"punctuation"`
	Spacing     featureSelectViewState `json:"spacing"`
	// When is when the clean-up runs: Value is the chosen option's label.
	When featureSelectViewState `json:"when"`
}

type featureModelsViewState struct {
	Prefix   string                        `json:"prefix"`
	Before   []featureModelNoticeViewState `json:"before"`
	After    []featureModelNoticeViewState `json:"after"`
	ASRLabel string                        `json:"asr_label"`
	LLMLabel string                        `json:"llm_label"`
	ASR      featureSelectViewState        `json:"asr"`
	LLM      featureSelectViewState        `json:"llm"`
	Cleanup  featureCleanupViewState       `json:"cleanup"`
	// ASRStatus and LLMStatus are the models the pickers stand for, with
	// their actions beside them (no trip to Settings).
	ASRStatus *featureModelStatusViewState `json:"asr_status,omitempty"`
	LLMStatus *featureModelStatusViewState `json:"llm_status,omitempty"`
}

// featureModelStatusViewState is a catalogue model's size and actions
// (download, cancel, delete) with its progress, or a remote service's
// state with Edit….
type featureModelStatusViewState struct {
	Key      string                   `json:"key"`
	Text     string                   `json:"text"`
	ModelID  string                   `json:"model_id,omitempty"`
	Actions  []modelActionViewState   `json:"actions,omitempty"`
	Progress *modelProgressViewState  `json:"progress,omitempty"`
	Error    *modelErrorViewState     `json:"error,omitempty"`
	Service  *featureServiceViewState `json:"service,omitempty"`
}

type featureServiceViewState struct {
	Kind                   string `json:"kind"`
	ID                     string `json:"id"`
	Status                 string `json:"status"`
	EditLabel              string `json:"edit_label"`
	EditAccessibilityLabel string `json:"edit_accessibility_label"`
}

// featureModelStatusInput is the model a picker stands for: a catalogue
// model (Model) or a set-up remote service (Service); neither shows nothing.
type featureModelStatusInput struct {
	Model   *models.Model
	Status  models.Status
	Service *remoteServiceStateInput
	// PackLeft is what the recommended pack still has to download, set
	// when the row is the guide's recommendation: the click downloads the
	// speech model and its draft, so the label counts both, as the
	// guide's and Home's do.
	PackLeft string
}

type featureModelsStateInput struct {
	Feature  string
	Settings settings.Settings
	ReadyASR []local.Model
	ShownASR []local.Model
	ReadyLLM []local.Model
	Local    *featureUI
	// ASRStatus, LLMStatus: the pickers' models; ModelDeciding is the
	// model whose deletion is being weighed.
	ASRStatus, LLMStatus featureModelStatusInput
	ModelDeciding        string
}

func buildFeatureModelsViewState(translator *i18n.Translator, input featureModelsStateInput) featureModelsViewState {
	feature := input.Feature
	f := featureOf(input.Settings, feature)
	enhance := feature != hotkey.Transcribe || input.Settings.Features.Transcribe.Enhance
	optionsA, automaticA := modelOptionsFor(translator, input.ReadyASR, input.ShownASR)
	optionsL, automaticL := modelOptionsFor(translator, input.ReadyLLM, input.ReadyLLM)
	state := featureModelsViewState{
		Prefix: uitext.FeaturePrefix(feature),
		ASR:    featureModelSelect(optionsA, input.ShownASR, modelLabel(input.ReadyASR, f.ASR, automaticA), len(input.ReadyASR) == 0),
		LLM:    featureModelSelect(optionsL, input.ReadyLLM, modelLabel(input.ReadyLLM, f.LLM, automaticL), len(input.ReadyLLM) == 0 || !enhance),
		Cleanup: featureCleanupViewState{
			Enhance: input.Settings.Features.Transcribe.Enhance, Cleanup: input.Settings.Features.Transcribe.Cleanup,
			Structure:   input.Settings.Features.Transcribe.Structure,
			Punctuation: featurePunctuation(translator, input.Settings.Features.Transcribe.PunctuationMode()),
			Spacing:     featureSpacing(translator, input.Settings.Features.Transcribe.SpacingMode()),
			When:        featureCleanWhen(translator, input.Settings.Features.Transcribe.CleanWhen()),
		},
	}
	state.ASRStatus = buildFeatureModelStatus(translator, state.Prefix+"-asr", input.ASRStatus, input.ModelDeciding)
	state.LLMStatus = buildFeatureModelStatus(translator, state.Prefix+"-llm", input.LLMStatus, input.ModelDeciding)
	if input.Local != nil {
		state.ASR.Value = selectValue(input.Local.asr, state.ASR)
		state.LLM.Value = selectValue(input.Local.llm, state.LLM)
	}
	openModels := featureModelNoticeViewState{Key: uitext.FeaturePrefix(feature) + "-no-asr", Action: "models", ActionLabel: translator.T("Open Speech models")}
	if len(input.ReadyASR) == 0 {
		openModels.Warning = true
		switch feature {
		case hotkey.Translate:
			openModels.Text = translator.T("No speech model is installed, so only selected text can be translated.")
			openModels.Warning = false
		case hotkey.Rewrite:
			openModels.Text = translator.T("No speech model is installed. Install one to rewrite.")
		default:
			openModels.Text = translator.T("No speech model is installed. Install one to transcribe.")
		}
		state.Before = append(state.Before, openModels)
	}
	setUpLLM := featureModelNoticeViewState{Key: uitext.FeaturePrefix(feature) + "-no-llm", Action: "language", ActionLabel: translator.T("Set up a language model"), Warning: true}
	if len(input.ReadyLLM) == 0 {
		switch feature {
		case hotkey.Translate:
			setUpLLM.Text = translator.T("No language model is set up. Set one up to translate.")
			state.Before = append(state.Before, setUpLLM)
		case hotkey.Rewrite:
			setUpLLM.Text = translator.T("No language model is set up. Set one up to rewrite.")
			state.Before = append(state.Before, setUpLLM)
		}
	}
	switch feature {
	case hotkey.Translate:
		state.ASRLabel, state.LLMLabel = translator.T("Speech model for Translate"), translator.T("Language model for Translate")
	case hotkey.Rewrite:
		state.ASRLabel, state.LLMLabel = translator.T("Speech model for Rewrite"), translator.T("Language model for Rewrite")
	default:
		state.ASRLabel, state.LLMLabel = translator.T("Speech model for Transcribe"), translator.T("Language model for Transcribe")
	}
	if feature == hotkey.Transcribe && len(input.ReadyLLM) == 0 && enhance {
		setUpLLM.Key = "tr-no-llm"
		setUpLLM.Warning = false
		setUpLLM.Text = translator.T("No language model is set up, so the text is typed as recognised, without clean-up.")
		state.After = append(state.After, setUpLLM)
	}
	return state
}

func buildFeatureModelStatus(translator *i18n.Translator, key string, input featureModelStatusInput, deciding string) *featureModelStatusViewState {
	if model := input.Model; model != nil {
		status := input.Status
		sizeText := modelSizeTextFor(translator, *model, status)
		if input.PackLeft != "" && !status.Downloading && !status.Installed && !status.OnDisk && status.Done == 0 {
			sizeText = translator.T("%s download", input.PackLeft)
		}
		state := &featureModelStatusViewState{
			Key: key + "-model", ModelID: model.ID,
			Text:     uitext.ModelNameFor(translator, model.ID) + " · " + sizeText,
			Actions:  buildModelActions(translator, modelsViewStateInput{ModelDeciding: deciding}, *model, status),
			Progress: buildModelProgress(translator, *model, status),
		}
		if status.Err != nil && !status.Downloading {
			message, detail := uitext.DownloadErrorTextFor(translator, status.Err)
			state.Error = &modelErrorViewState{Message: message, Detail: detail, RetryLabel: translator.T("Try again")}
		}
		return state
	}
	if input.Service == nil || !input.Service.Configured {
		return nil
	}
	card := buildRemoteProviderCardState(translator, *input.Service)
	return &featureModelStatusViewState{
		Key: key + "-service", Text: card.Name + " · " + card.StatusText,
		Service: &featureServiceViewState{
			Kind: card.Kind, ID: card.ID, Status: card.Status,
			EditLabel: translator.T("Edit…"), EditAccessibilityLabel: translator.T("Edit %s", card.Name),
		},
	}
}

func featureModelSelect(labels []string, models []local.Model, value string, disabled bool) featureSelectViewState {
	state := featureSelectViewState{Value: value, Disabled: disabled}
	for index, label := range labels {
		option := featureOptionViewState{Label: label}
		if index > 0 && index-1 < len(models) {
			option.Value = models[index-1].ID
		}
		state.Options = append(state.Options, option)
	}
	return state
}

func selectValue(value string, state featureSelectViewState) string {
	if slices.ContainsFunc(state.Options, func(option featureOptionViewState) bool { return option.Label == value }) {
		return value
	}
	return state.Value
}

var endWordPresets = []string{"over", "end", "完毕", "好了"}

type featureEndWordViewState struct {
	Value      string                   `json:"value"`
	Current    string                   `json:"current"`
	Custom     bool                     `json:"custom"`
	CustomText string                   `json:"custom_text"`
	Options    []featureOptionViewState `json:"options"`
}

type featureEndWordStateInput struct {
	Current   string
	Streaming bool
	Local     *keyRow
}

func buildFeatureEndWordViewState(translator *i18n.Translator, input featureEndWordStateInput) *featureEndWordViewState {
	if !input.Streaming {
		return nil
	}
	off, custom := translator.T("Off"), translator.T("Custom…")
	state := &featureEndWordViewState{Current: input.Current, Value: off}
	for _, word := range slices.Concat([]string{""}, endWordPresets) {
		label := word
		if word == "" {
			label = off
		}
		state.Options = append(state.Options, featureOptionViewState{Label: label, Value: word})
	}
	state.Options = append(state.Options, featureOptionViewState{Label: custom, Custom: true})
	switch {
	case input.Local != nil && input.Local.custom:
		state.Custom, state.Value, state.CustomText = true, custom, input.Local.text
	case input.Current == "":
	case slices.Contains(endWordPresets, input.Current):
		state.Value = input.Current
	default:
		state.Custom, state.Value, state.CustomText = true, custom, input.Current
	}
	return state
}

func normalizeFeatureEndWord(word string) string {
	return strings.Join(strings.Fields(word), " ")
}

// featurePunctuation is the Transcribe page's trailing-punctuation choice
// (settings.Transcribe.PunctuationMode).
func featurePunctuation(translator *i18n.Translator, mode string) featureSelectViewState {
	state := featureSelectViewState{Options: []featureOptionViewState{
		{Label: translator.T("Keep all punctuation"), Value: settings.PunctuationKeep},
		{Label: translator.T("No end punctuation"), Value: settings.PunctuationNoEnd},
	}}
	for _, option := range state.Options {
		if option.Value == mode {
			state.Value = option.Label
		}
	}
	return state
}

// featureSpacing is the Transcribe page's CJK/Latin/digit spacing choice
// (settings.Transcribe.SpacingMode).
func featureSpacing(translator *i18n.Translator, mode string) featureSelectViewState {
	state := featureSelectViewState{Options: []featureOptionViewState{
		{Label: translator.T("Off"), Value: settings.SpacingOff},
		{Label: translator.T("No spaces"), Value: settings.SpacingRemove},
		{Label: translator.T("Add spaces"), Value: settings.SpacingAdd},
	}}
	for _, option := range state.Options {
		if option.Value == mode {
			state.Value = option.Label
		}
	}
	return state
}

// featureCleanWhen is the Transcribe page's choice of when the clean-up
// runs (settings.Transcribe.CleanWhen), fastest and costliest first.
func featureCleanWhen(translator *i18n.Translator, when string) featureSelectViewState {
	state := featureSelectViewState{Options: []featureOptionViewState{
		{Label: translator.T("Fastest: clean up at each pause"), Short: translator.T("Fastest"), Value: settings.CleanAhead,
			Note: translator.T("The result is ready as soon as you stop. Sends the whole text at every pause, so it makes the most requests."),
			Effects: []string{
				translator.T("After you stop: well under a second, however long you spoke."),
				translator.T("Up to 20 requests a recording."),
				translator.T("Past 45 s: about 12 times the input tokens, and some models leave more fillers in."),
			}},
		{Label: translator.T("Balanced: clean up finished sentences"), Short: translator.T("Balanced"), Value: settings.CleanTurns,
			Note: translator.T("Sends each sentence once you finish it. Fewer requests; the result comes a little later."),
			Effects: []string{
				translator.T("After you stop: about a second, however long you spoke."),
				translator.T("Clean-up within 2 points of Fewest requests in the evaluation."),
				translator.T("One request per block of sentences."),
			}},
		{Label: translator.T("Fewest requests: clean up once you stop"), Short: translator.T("Fewest requests"), Value: settings.CleanAtStop,
			Note: translator.T("Sends one request after you stop. The fewest requests and the longest wait, with the best clean-up."),
			Effects: []string{
				translator.T("One request: the fewest tokens."),
				translator.T("The wait grows with the recording: about 7 s for 5 minutes, 50 s for 40 minutes, on a fast remote model."),
				translator.T("The model reads the whole text at once and catches every correction: the best clean-up in the evaluation."),
			}},
	}}
	for _, option := range state.Options {
		if option.Value == when {
			state.Value = option.Label
		}
	}
	return state
}
