package main

import (
	"fmt"

	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/models"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/uitext"
)

// meetingANEInput is how the Neural Engine models are doing (meeting_ane.go).
type meetingANEInput struct {
	// Bin: this build has voxtnew-ane. Speakers: the loaded engine has Nemotron 3.
	Bin, Speakers bool
	// Wanted: a Neural Engine model was chosen and meetings use it once it is ready.
	Wanted bool
	// MeetingActive: a meeting keeps its speech model until it ends.
	MeetingActive bool
	Status        map[string]models.Status
	Warm          aneWarm
}

// addNeuralEngine adds the installed Neural Engine models to a meeting's
// speech models. One that is chosen says how it is doing.
func (state *settingsMeetingViewState) addNeuralEngine(translator *i18n.Translator, m settings.Meeting, input meetingANEInput) {
	on := m.PowerSaving || input.Wanted
	if !input.Bin {
		if on {
			state.ASRNote = translator.T("This build does not support the Neural Engine. Meetings use the speech model.")
		}
		return
	}
	chosen, installed := aneModelID(m), false
	for _, x := range aneModels() {
		if !input.Status[x.ID].Installed {
			continue
		}
		label := translator.T("%s (uses less power)", x.Name)
		state.ASROptions = append(state.ASROptions, settingsLanguageViewState{Code: x.ID, Label: label})
		state.ASRDisabled = false
		if on && x.ID == chosen {
			state.ASRSelected, installed = label, true
		}
	}
	if installed {
		state.ASRNote = aneNote(translator, m.PowerSaving, input)
	}
}

// aneNote says how the chosen Neural Engine model is doing.
func aneNote(translator *i18n.Translator, on bool, input meetingANEInput) string {
	nem := input.Status[models.AuxNemotronDiar]
	switch {
	case nem.Downloading:
		return translator.T("Downloading Nemotron 3, which tells the speakers apart (%s)…", fmt.Sprintf("%d%%", percent(nem.Done, nem.Total)))
	case !nem.Installed && nem.Err != nil:
		text, _ := uitext.DownloadErrorTextFor(translator, nem.Err)
		return translator.T("Could not download Nemotron 3, which tells the speakers apart: %s", text)
	case input.Warm.err != "":
		return translator.T("Could not load the Neural Engine model (%s). Meetings use the speech model.", input.Warm.err)
	case !on || !nem.Installed || !input.Warm.ready || !input.Speakers:
		return translator.T("Preparing the model for the Neural Engine… The first time takes about a minute.")
	}
	return translator.T("Runs on the Neural Engine. Names are heard less accurately, as it does not use the dictionary")
}

// aneModelAbout says what a model is good for, from the evaluation on real
// recordings (docs/eval.md).
func aneModelAbout(translator *i18n.Translator, m models.Model) string {
	if m.ID == models.ANECohere2B {
		return translator.T("More accurate than Nano on real meetings. It uses about a third of the Neural Engine during a meeting.")
	}
	return translator.T("Uses less than half of 2B's Neural Engine time and a quarter of its download size, but makes more errors on real meetings.")
}
