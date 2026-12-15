package main

import (
	"fmt"
	"slices"

	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/models"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/uitext"
)

// powerSavingViewState is the Power-saving meeting mode row (meeting_ane.go):
// the switch, the Neural Engine models to choose and download, and the
// chosen model's load status.
type powerSavingViewState struct {
	On bool `json:"on,omitempty"`
	// CanTurnOn: the chosen model is installed and loaded, so the switch
	// can be turned on. The switch can always be turned off.
	CanTurnOn bool `json:"can_turn_on,omitempty"`
	// Locked: a meeting is on; its speakers keep one labeller, so the switch waits for it to end.
	Locked bool `json:"locked,omitempty"`
	// ModelLocked: the switch is on, so the model cannot be changed;
	// LockNote names the model in use and how to change it.
	ModelLocked bool   `json:"model_locked,omitempty"`
	LockNote    string `json:"lock_note,omitempty"`
	// NeedsNote says what else a model's download brings (Nemotron 3).
	// CanRetryNeeds: Nemotron 3 failed to download for an installed model.
	NeedsNote     string `json:"needs_note,omitempty"`
	CanRetryNeeds bool   `json:"can_retry_needs,omitempty"`
	// Choices are the picker labels for Models; Choice is the chosen index.
	Choices []string            `json:"choices,omitempty"`
	Choice  int                 `json:"choice,omitempty"`
	Models  []aneModelViewState `json:"models,omitempty"`
	// Status is the chosen model's load status. Warning says why meetings
	// use the speech model.
	Status  string `json:"status,omitempty"`
	Warning string `json:"warning,omitempty"`
}

// aneModelViewState is one Neural Engine model: its description, download
// state and buttons.
type aneModelViewState struct {
	ID    string `json:"id"`
	Name  string `json:"name"`
	About string `json:"about"`
	// Size is the download state, worded as in the speech model rows.
	Size        string  `json:"size"`
	Progress    float64 `json:"progress,omitempty"`
	Error       string  `json:"error,omitempty"`
	CanDownload bool    `json:"can_download,omitempty"`
	CanCancel   bool    `json:"can_cancel,omitempty"`
	CanDelete   bool    `json:"can_delete,omitempty"`
}

func buildPowerSavingViewState(translator *i18n.Translator, input settingsExperimentalStateInput) powerSavingViewState {
	m := input.Features.Meeting
	state := powerSavingViewState{On: m.PowerSaving, ModelLocked: m.PowerSaving}
	if !input.ANEBin {
		state.Warning = translator.T("This build does not support the Neural Engine. Meetings use the speech model.")
		return state
	}
	chosen := aneModelID(m)
	if n, ok := models.Lookup(models.AuxNemotronDiar); ok {
		state.NeedsNote = translator.T("Downloading a model also downloads Nemotron 3 (%s), which tells the speakers apart.", uitext.HumanBytes(n.Size()))
	}
	for i, x := range aneModels() {
		if x.ID == chosen && state.ModelLocked {
			state.LockNote = translator.T("Using %s. To switch models, turn off Power-saving meeting mode above, choose another model, then turn it back on.", aneModelShortName(x))
		}
		st := input.ANEStatus[x.ID]
		row := aneModelViewState{ID: x.ID, Name: x.Name, About: aneModelAbout(translator, x), Size: modelSizeTextFor(translator, x, st)}
		switch {
		case st.Downloading:
			row.CanCancel = true
			if st.Total > 0 {
				row.Progress = float64(st.Done) / float64(st.Total)
			}
		case !st.Installed:
			row.CanDownload = true
			if st.Err != nil {
				row.Error, _ = uitext.DownloadErrorTextFor(translator, st.Err)
			}
		default:
			row.CanDelete = true
		}
		state.Choices = append(state.Choices, aneModelChoice(translator, x))
		if x.ID == chosen {
			state.Choice = i
		}
		state.Models = append(state.Models, row)
	}
	warm := input.ANEWarm
	preparing := translator.T("Preparing the model for the Neural Engine… The first time takes about a minute.")
	nem := input.ANEStatus[models.AuxNemotronDiar]
	switch {
	case !input.ANEStatus[chosen].Installed:
		state.Status = translator.T("Download the chosen model first. Power-saving meeting mode can be turned on once it is ready.")
	case nem.Downloading:
		state.Status = translator.T("Downloading Nemotron 3, which tells the speakers apart (%s)…", fmt.Sprintf("%d%%", percent(nem.Done, nem.Total)))
	case !nem.Installed && nem.Err != nil:
		text, _ := uitext.DownloadErrorTextFor(translator, nem.Err)
		state.Warning = translator.T("Could not download Nemotron 3, which tells the speakers apart: %s", text)
		state.CanRetryNeeds = true
	case !nem.Installed:
		state.Status = preparing
	case warm.loading:
		state.Status = preparing
	case warm.err != "":
		state.Warning = translator.T("Could not load the Neural Engine model (%s). Meetings use the speech model.", warm.err)
	case !warm.ready || !input.ANESpeakers:
		// The warm-up has not started yet (it starts with the app), or the
		// loaded engine predates Nemotron 3 and the new one is next.
		state.Status = preparing
	case state.On:
		state.Status = translator.T("Meetings are recognised on the Neural Engine.")
	default:
		state.CanTurnOn = true
		state.Status = translator.T("The model is ready. Turn on power-saving meeting mode to use it.")
	}
	if input.MeetingActive {
		state.Locked = true
		state.Status = translator.T("Power-saving meeting mode can be changed once the current meeting ends.")
	}
	return state
}

// aneModelShortName is "2B" or "Nano".
func aneModelShortName(m models.Model) string {
	if m.ID == models.ANECohere2B {
		return "2B"
	}
	return "Nano"
}

// aneModelChoice is a model's name in the picker, "(recommended)" on the
// catalogue's default.
func aneModelChoice(translator *i18n.Translator, m models.Model) string {
	if m.Default {
		return translator.T("%s (recommended)", aneModelShortName(m))
	}
	return aneModelShortName(m)
}

// aneModelAbout says what a model is good for, from the evaluation on real
// recordings (docs/eval.md).
func aneModelAbout(translator *i18n.Translator, m models.Model) string {
	if m.ID == models.ANECohere2B {
		return translator.T("More accurate than Nano on real meetings. It uses about a third of the Neural Engine during a meeting.")
	}
	return translator.T("Uses less than half of 2B's Neural Engine time and a quarter of its download, but makes more errors on real meetings.")
}

// aneModelIndex is the chosen model's place in the picker.
func aneModelIndex(m settings.Meeting) int {
	return max(0, slices.IndexFunc(aneModels(), func(x models.Model) bool { return x.ID == aneModelID(m) }))
}
