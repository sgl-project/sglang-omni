package main

import (
	"fmt"
	"slices"
	"sort"
	"strings"

	"github.com/sgl-project/sglang-omni/Voxt/internal/dictation"
	"github.com/sgl-project/sglang-omni/Voxt/internal/hotkey"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/local"
	"github.com/sgl-project/sglang-omni/Voxt/internal/models"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/uitext"
)

type modelActionViewState struct {
	Kind               modelActionKind `json:"kind"`
	ModelID            string          `json:"model_id"`
	ModelKind          string          `json:"model_kind,omitempty"`
	Label              string          `json:"label"`
	AccessibilityLabel string          `json:"accessibility_label"`
	Disabled           bool            `json:"disabled,omitempty"`
}

type modelProgressViewState struct {
	Fraction float64 `json:"fraction"`
	Label    string  `json:"label"`
}

type modelErrorViewState struct {
	Message    string `json:"message"`
	Detail     string `json:"detail"`
	RetryLabel string `json:"retry_label"`
}

type modelDraftViewState struct {
	ModelID       string                  `json:"model_id"`
	ParentID      string                  `json:"parent_id"`
	Help          string                  `json:"help"`
	Installed     bool                    `json:"installed"`
	NeedsDownload bool                    `json:"needs_download"`
	SizeText      string                  `json:"size_text"`
	On            bool                    `json:"on"`
	SwitchLabel   string                  `json:"switch_label"`
	Actions       []modelActionViewState  `json:"actions"`
	Progress      *modelProgressViewState `json:"progress,omitempty"`
	Error         *modelErrorViewState    `json:"error,omitempty"`
}

type modelRowViewState struct {
	ID         string                  `json:"id"`
	Kind       string                  `json:"kind"`
	Name       string                  `json:"name"`
	Default    bool                    `json:"default"`
	Installed  bool                    `json:"installed"`
	SizeText   string                  `json:"size_text"`
	StatusText string                  `json:"status_text,omitempty"`
	Used       string                  `json:"used,omitempty"`
	FamilyText string                  `json:"family_text,omitempty"`
	Languages  string                  `json:"languages,omitempty"`
	Actions    []modelActionViewState  `json:"actions"`
	Progress   *modelProgressViewState `json:"progress,omitempty"`
	Error      *modelErrorViewState    `json:"error,omitempty"`
	Draft      *modelDraftViewState    `json:"draft,omitempty"`
}

type modelCardViewState struct {
	Key        string              `json:"key"`
	FamilyName string              `json:"family_name,omitempty"`
	Languages  string              `json:"languages,omitempty"`
	Rows       []modelRowViewState `json:"rows"`
}

type modelsChoiceViewState struct {
	Label string `json:"label"`
	Value string `json:"value"`
}

// modelsAdvancedViewState is a setting of the speech models, chosen from a list.
type modelsAdvancedViewState struct {
	Open      bool                    `json:"open"`
	Locale    string                  `json:"locale"`
	Value     string                  `json:"value"`
	Selection string                  `json:"selection"`
	Options   []modelsChoiceViewState `json:"options"`
}

type modelPlainDeleteViewState struct {
	ID     string `json:"id"`
	Name   string `json:"name"`
	Prompt string `json:"prompt"`
	Detail string `json:"detail"`
}

type modelSharedDeleteViewState struct {
	ID           string `json:"id"`
	Name         string `json:"name"`
	ForAll       bool   `json:"for_all"`
	RemovePrompt string `json:"remove_prompt"`
	RemoveDetail string `json:"remove_detail"`
	AllPrompt    string `json:"all_prompt"`
	AllDetail    string `json:"all_detail"`
}

type modelsDeleteViewState struct {
	Plain  *modelPlainDeleteViewState  `json:"plain,omitempty"`
	Shared *modelSharedDeleteViewState `json:"shared,omitempty"`
}

type modelsNetworkViewState struct {
	Open       bool   `json:"open"`
	ProxyError string `json:"proxy_error,omitempty"`
}

type modelsViewState struct {
	ASR        []modelCardViewState    `json:"asr"`
	Dictation  *modelCardViewState     `json:"dictation,omitempty"`
	LLM        []modelCardViewState    `json:"llm"`
	ShowLLM    bool                    `json:"show_llm"`
	Hidden     []modelCardViewState    `json:"hidden"`
	HiddenOpen bool                    `json:"hidden_open"`
	Advanced   modelsAdvancedViewState `json:"advanced"`
	// Backend is nil where there is no choice of it.
	Backend       *modelsAdvancedViewState `json:"backend,omitempty"`
	Delete        modelsDeleteViewState    `json:"delete"`
	Network       modelsNetworkViewState   `json:"network"`
	SpeechContext string                   `json:"speech_context"`
	// SpeechContextUnused: every feature's speech model takes no context
	// (#4067), so the editor says so.
	SpeechContextUnused bool                      `json:"speech_context_unused"`
	Assignment          *modelAssignmentViewState `json:"assignment,omitempty"`
	NoRuntimeText       string                    `json:"no_runtime_text,omitempty"`
}

type modelsViewStateInput struct {
	Catalog       []models.Model
	Status        map[string]models.Status
	Memory        map[string]int64
	Settings      settings.Settings
	InstalledASR  []local.Model
	InstalledLLM  []local.Model
	ModelAsk      string
	ModelAskFree  int64
	ModelShared   *sharedDelete
	ModelDeciding string
	NetworkOpen   bool
	NetworkForm   networkForm
	Assignment    *modelAssignmentStateInput
	// SpeechContextUnused: Transcribe, Translate and Rewrite all use a
	// local speech model that takes no context.
	SpeechContextUnused bool
	// NoRuntime: this copy has no omni runtime, so no local speech model
	// can run. Downloads and Apply to are not offered, and the page says
	// so (models_controller.go's probe).
	NoRuntime bool
	// NeuralEngine: this copy can run the Neural Engine models.
	NeuralEngine bool
}

func buildModelsViewState(translator *i18n.Translator, input modelsViewStateInput) modelsViewState {
	state := modelsViewState{
		ASR: buildModelCards(translator, input, models.ASR), LLM: buildModelCards(translator, input, models.LLM),
		Advanced: buildModelsAdvancedViewState(translator, input), Delete: buildModelsDeleteViewState(translator, input),
		Network: modelsNetworkViewState{Open: input.NetworkOpen, ProxyError: input.NetworkForm.proxyErr}, SpeechContext: input.Settings.Dictionary.SpeechContext,
		SpeechContextUnused: input.SpeechContextUnused,
	}
	if input.NoRuntime {
		state.NoRuntimeText = i18n.PlatformFor(translator,
			"This version of Voxt cannot run speech models on this Mac: it has no local runtime. Use an online speech service below.",
			"This version of Voxt cannot run speech models on this PC: it has no local runtime. Use an online speech service below.")
	}
	state.Backend = buildModelsBackendViewState(translator, input)
	state.Dictation = buildDictationCard(translator, input)
	if input.Assignment != nil {
		assignment := buildModelAssignmentViewState(translator, *input.Assignment)
		state.Assignment = &assignment
	}
	for _, model := range input.Catalog {
		if model.Kind == models.LLM && modelShown(model, input.Status[model.ID], speechBackend(input.Settings.Models)) {
			state.ShowLLM = true
			break
		}
	}
	return state
}

func buildModelCards(translator *i18n.Translator, input modelsViewStateInput, kind models.Kind) []modelCardViewState {
	if kind != models.ASR {
		var cards []modelCardViewState
		for _, model := range input.Catalog {
			if model.Kind == kind && modelShown(model, input.Status[model.ID], speechBackend(input.Settings.Models)) {
				cards = append(cards, buildSingleModelCard(translator, input, model))
			}
		}
		return cards
	}
	var families []string
	byFamily := map[string][]models.Model{}
	for _, model := range input.Catalog {
		if model.Kind != kind || !modelShown(model, input.Status[model.ID], speechBackend(input.Settings.Models)) || model.NeuralEngine() && !input.NeuralEngine {
			continue
		}
		if byFamily[model.Family] == nil {
			families = append(families, model.Family)
		}
		byFamily[model.Family] = append(byFamily[model.Family], model)
	}
	var cards []modelCardViewState
	for _, family := range families {
		list := byFamily[family]
		if len(list) == 1 {
			cards = append(cards, buildSingleModelCard(translator, input, list[0]))
			continue
		}
		rows := make([]modelRowViewState, len(list))
		for index, model := range list {
			rows[index] = buildModelRowViewState(translator, input, model)
		}
		cards = append(cards, modelCardViewState{
			Key: "family-" + family, FamilyName: uitext.FamilyName(family),
			Languages: uitext.ModelLanguagesFor(translator, list[0].ID), Rows: rows,
		})
	}
	return cards
}

func buildSingleModelCard(translator *i18n.Translator, input modelsViewStateInput, model models.Model) modelCardViewState {
	row := buildModelRowViewState(translator, input, model)
	row.Languages = uitext.ModelLanguagesFor(translator, model.ID)
	return modelCardViewState{Key: "model-" + model.ID, Rows: []modelRowViewState{row}}
}

func dictationListed(input modelsViewStateInput) bool {
	return slices.ContainsFunc(input.InstalledASR, func(model local.Model) bool { return model.ID == dictation.ModelID })
}

func buildDictationCard(translator *i18n.Translator, input modelsViewStateInput) *modelCardViewState {
	if !dictationListed(input) {
		return nil
	}
	row := modelRowViewState{
		ID: dictation.ModelID, Kind: string(local.ASR), Name: uitext.ModelNameFor(translator, dictation.ModelID),
		SizeText: i18n.PlatformFor(translator, "Built into macOS", "Built into Windows"), StatusText: translator.T("Ready"),
		Used: modelsUsedBy(translator, input.Settings, input.InstalledASR, input.InstalledLLM, local.ASR, dictation.ModelID), Languages: uitext.ModelLanguagesFor(translator, dictation.ModelID),
	}
	row.Actions = buildAssignAction(translator, models.Model{Kind: models.ASR, ID: dictation.ModelID})
	return &modelCardViewState{Key: "model-" + dictation.ModelID, Rows: []modelRowViewState{row}}
}

// buildAssignAction offers Apply to on a model that is installed: the
// features it serves may use it, without visiting each one's page.
func buildAssignAction(translator *i18n.Translator, model models.Model) []modelActionViewState {
	return []modelActionViewState{{
		Kind: modelActionAssign, ModelID: model.ID, ModelKind: string(model.Kind), Label: translator.T("Apply to"),
		AccessibilityLabel: translator.T("Apply %s to features", uitext.ModelNameFor(translator, model.ID)),
	}}
}

func buildModelRowViewState(translator *i18n.Translator, input modelsViewStateInput, model models.Model) modelRowViewState {
	status := input.Status[model.ID]
	usedBy := modelsUsedBy(translator, input.Settings, input.InstalledASR, input.InstalledLLM, local.Kind(model.Kind), model.ID)
	sizeText, familyText := modelSizeTextFor(translator, model, status), modelFamilyTextFor(translator, model, status)
	if status.Downloading && status.WaitingFor != "" {
		sizeText, familyText = familyText, ""
	}
	row := modelRowViewState{
		ID: model.ID, Kind: string(model.Kind), Name: uitext.ModelNameFor(translator, model.ID),
		Default: model.Default && !model.Retired, Installed: status.Installed, SizeText: sizeText, FamilyText: familyText,
	}
	switch {
	case status.Downloading:
		row.StatusText = translator.T("Downloading…")
	case status.Installed:
		row.StatusText, row.Used = translator.T("Installed"), usedBy
	case !status.OnDisk:
		row.StatusText = translator.T("Not downloaded")
	}
	row.Actions = buildModelActions(translator, input, model, status)
	if model.NeuralEngine() {
		// For meetings only, so there are no features to choose.
		row.FamilyText = aneModelAbout(translator, model)
		if m := input.Settings.Features.Meeting; status.Installed && m.PowerSaving && aneModelID(m) == model.ID {
			row.Used = translator.T("Used by %s", uitext.FeatureTitleFor(translator, hotkey.Meeting))
		}
	} else if status.Installed && !model.Retired && !input.NoRuntime {
		row.Actions = append(row.Actions, buildAssignAction(translator, model)...)
	}
	row.Progress = buildModelProgress(translator, model, status)
	if status.Err != nil && !status.Downloading {
		message, detail := uitext.DownloadErrorTextFor(translator, status.Err)
		row.Error = &modelErrorViewState{Message: message, Detail: detail, RetryLabel: translator.T("Try again")}
	}
	draftStatus := input.Status[model.Draft]
	if model.Draft != "" && (status.Installed || draftStatus.Installed || draftStatus.OnDisk || draftStatus.Downloading || draftStatus.Done > 0) {
		row.Draft = buildModelDraftViewState(translator, input, model, draftStatus)
	}
	return row
}

func buildModelProgress(translator *i18n.Translator, model models.Model, status models.Status) *modelProgressViewState {
	if !status.Downloading {
		return nil
	}
	fraction := 0.0
	if status.Total > 0 {
		fraction = float64(status.Done) / float64(status.Total)
	}
	return &modelProgressViewState{Fraction: fraction, Label: translator.T("Downloading %s", uitext.ModelNameFor(translator, model.ID))}
}

func buildModelActions(translator *i18n.Translator, input modelsViewStateInput, model models.Model, status models.Status) []modelActionViewState {
	name := uitext.ModelNameFor(translator, model.ID)
	switch {
	case status.Downloading:
		return []modelActionViewState{{Kind: modelActionCancel, ModelID: model.ID, Label: translator.T("Cancel"), AccessibilityLabel: translator.T("Cancel downloading %s", name)}}
	case status.Installed:
		label, tooltip := translator.T("Delete"), translator.T("Delete %s…", name)
		if model.Borrowed {
			label, tooltip = translator.T("Remove"), translator.T("Remove %s…", name)
		}
		return []modelActionViewState{{Kind: modelActionDelete, ModelID: model.ID, Label: label, AccessibilityLabel: tooltip, Disabled: input.ModelDeciding == model.ID}}
	case model.Retired:
		if status.Done > 0 {
			return []modelActionViewState{{Kind: modelActionDiscard, ModelID: model.ID, Label: translator.T("Delete"), AccessibilityLabel: translator.T("Delete the partial download of %s", name)}}
		}
	case model.Borrowed || status.OnDisk:
		if status.OnDisk && !input.NoRuntime {
			return []modelActionViewState{{Kind: modelActionUse, ModelID: model.ID, Label: translator.T("Use it"), AccessibilityLabel: translator.T("Use %s", name)}}
		}
	default:
		var actions []modelActionViewState
		elsewhere := status.Elsewhere != ""
		if status.Done > 0 && !elsewhere {
			actions = append(actions, modelActionViewState{Kind: modelActionDiscard, ModelID: model.ID, Label: translator.T("Delete"), AccessibilityLabel: translator.T("Delete the partial download of %s", name)})
		}
		label := translator.T("Download")
		switch {
		case status.DeletedBy != "":
			label = translator.T("Download again")
		case status.Done > 0 && !elsewhere:
			label = translator.T("Resume")
		}
		if status.Err == nil && !input.NoRuntime {
			actions = append(actions, modelActionViewState{Kind: modelActionDownload, ModelID: model.ID, Label: label, AccessibilityLabel: translator.T("Download %s", name), Disabled: elsewhere})
		}
		return actions
	}
	return nil
}

func buildModelDraftViewState(translator *i18n.Translator, input modelsViewStateInput, parent models.Model, status models.Status) *modelDraftViewState {
	draft, _ := models.Lookup(parent.Draft)
	state := &modelDraftViewState{
		ModelID: draft.ID, ParentID: parent.ID, Installed: status.Installed,
		SizeText: modelSizeTextFor(translator, draft, status),
		Help:     translator.T("Uses speculative decoding: a small draft model (%s) proposes several words at a time, and the speech model checks them. It needs the draft downloaded.", uitext.HumanBytes(draft.Size())),
	}
	state.Actions = buildModelActions(translator, input, draft, status)
	state.Progress = buildModelProgress(translator, draft, status)
	if status.Err != nil && !status.Downloading {
		message, detail := uitext.DownloadErrorTextFor(translator, status.Err)
		state.Error = &modelErrorViewState{Message: message, Detail: detail, RetryLabel: translator.T("Try again")}
	}
	return state
}

func buildModelsAdvancedViewState(translator *i18n.Translator, input modelsViewStateInput) modelsAdvancedViewState {
	labels := keepLabelsFor(translator)
	options := make([]modelsChoiceViewState, len(settings.KeepChoices))
	for index, value := range settings.KeepChoices {
		options[index] = modelsChoiceViewState{Label: labels[index], Value: value}
	}
	value := input.Settings.Models.KeepLoaded
	return modelsAdvancedViewState{
		Locale: translator.Locale(), Value: value,
		Selection: keepLabelFor(translator, value), Options: options,
	}
}

func buildModelsBackendViewState(translator *i18n.Translator, input modelsViewStateInput) *modelsAdvancedViewState {
	if !slices.ContainsFunc(input.Catalog, func(model models.Model) bool { return model.Backend != "" }) {
		return nil
	}
	state := &modelsAdvancedViewState{Locale: translator.Locale(), Options: []modelsChoiceViewState{
		{Label: translator.T("ExecuTorch (default)")}, {Label: "MLX", Value: string(models.BackendMLX)},
	}}
	choice := state.Options[0]
	if speechBackend(input.Settings.Models) == models.BackendMLX {
		choice = state.Options[1]
	}
	state.Value, state.Selection = choice.Value, choice.Label
	return state
}

func buildModelsDeleteViewState(translator *i18n.Translator, input modelsViewStateInput) modelsDeleteViewState {
	state := modelsDeleteViewState{}
	if input.ModelAsk != "" {
		free := input.ModelAskFree
		if free <= 0 {
			model, _ := models.Lookup(input.ModelAsk)
			free = model.Size()
		}
		state.Plain = &modelPlainDeleteViewState{
			ID: input.ModelAsk, Name: uitext.ModelNameFor(translator, input.ModelAsk), Prompt: translator.T("Delete %s?", uitext.ModelNameFor(translator, input.ModelAsk)),
			Detail: translator.T("This frees %s. You can download it again later.", uitext.HumanBytes(free)),
		}
	}
	if shared := input.ModelShared; shared != nil {
		name, apps, size := uitext.ModelNameFor(translator, shared.id), uitext.NamesFor(translator, shared.apps), uitext.HumanBytes(shared.bytes)
		state.Shared = &modelSharedDeleteViewState{
			ID: shared.id, Name: name, ForAll: shared.forAll,
			RemovePrompt: translator.T("Remove \"%s\" from Voxt?", name),
			RemoveDetail: i18n.PlatformNFor(translator, len(shared.apps), "%s also uses this model, so its files (%s) stay on this Mac.", "%s also use this model, so its files (%s) stay on this Mac.", "%s also uses this model, so its files (%s) stay on this PC.", "%s also use this model, so its files (%s) stay on this PC.", apps, size),
			AllPrompt:    translator.T("Delete \"%s\" for all apps?", name), AllDetail: translator.T("%s will need to download it again (%s).", apps, size),
		}
	}
	return state
}

func modelsViewCacheKey(input modelsViewStateInput, locale string) string {
	var key strings.Builder
	fmt.Fprintf(&key, "%s|%#v|%#v|%#v|", locale, input.Settings, input.InstalledASR, input.InstalledLLM)
	fmt.Fprintf(&key, "%s|%t|%s|%d|%#v|%s|", input.NetworkForm.proxyErr, input.NetworkOpen, input.ModelAsk, input.ModelAskFree, input.ModelShared, input.ModelDeciding)
	for _, model := range input.Catalog {
		status := input.Status[model.ID]
		fmt.Fprintf(&key, "%s:%t:%t:%t:%d:%d:%d:%s:%s:%v:%t:%s:%s:%s;", model.ID, status.Installed, status.OnDisk, status.Downloading, status.Done, status.Total, status.Libraries, status.WaitingFor, status.Elsewhere, status.Err, status.Mine, strings.Join(status.Users, ","), status.DeletedBy, status.Revision)
	}
	ids := make([]string, 0, len(input.Memory))
	for id := range input.Memory {
		ids = append(ids, id)
	}
	sort.Strings(ids)
	for _, id := range ids {
		fmt.Fprintf(&key, "%s:%d;", id, input.Memory[id])
	}
	fmt.Fprintf(&key, "|%t", input.Settings.Dictionary.SpeechContext != "")
	if assignment := input.Assignment; assignment != nil {
		fmt.Fprintf(&key, "|%s|%s|%t|%v", assignment.Kind, assignment.ID, assignment.Remote, assignment.Selected)
	}
	return key.String()
}
