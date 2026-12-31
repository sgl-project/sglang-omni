package main

// Keep speech models loaded and Stay fast when memory is short, in
// Settings → Models. Runtime idle timers and the saved settings are owned by models_controller.go.

import (
	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
)

func keepModelsLoaded(c *ui.Context, state *modelsAdvancedViewState, actions modelsActions, local *modelsLocalUI) {
	t := c.Theme()
	help := i18n.T("Loaded models start at once but keep using memory. Automatic unloads them after 10 minutes unused.")
	settingRowNoteTip(c, "models-keep", i18n.T("Keep speech models loaded"), help, i18n.T("Faster first word, uses memory"), func() {
		// The label follows the setting and the language, unless a
		// choice of this select is on its way to the setting.
		if want := state.Value + "\x00" + state.Locale; local.modelKeepFor != want {
			local.modelKeepSel, local.modelKeepFor = state.Selection, want
		}
		options := make([]string, len(state.Options))
		for index, option := range state.Options {
			options[index] = option.Label
		}
		if ui.Select(c.Key("models-keep-select"), &local.modelKeepSel, options).Label(i18n.T("Keep speech models loaded")).Width(px(t, 200)).Shrink(1).MinWidth(px(t, 140)).Changed() {
			for _, option := range state.Options {
				if option.Label == local.modelKeepSel {
					local.modelKeepFor = option.Value + "\x00" + state.Locale
					actions.setModelsKeepLoaded(option.Value)
					break
				}
			}
		}
	})
}

func keepModelsResident(c *ui.Context, state *modelsAdvancedViewState, actions modelsActions) {
	if !state.OffersKeepResident {
		return
	}
	title := i18n.T("Stay fast when memory is short")
	help := i18n.T("When memory is short, macOS can swap out a loaded speech model, and the next dictation waits for it. This keeps Qwen3-ASR in memory until Voxt unloads it, so other apps have less memory. A change applies the next time the model loads.")
	settingRowNoteTip(c, "models-keep-resident-row", title, help, i18n.T("For Qwen3-ASR. Other apps may run slower"), func() {
		if toggle(c.Key("models-keep-resident"), &state.KeepResident).Label(title).Changed() {
			actions.setModelsKeepResident(state.KeepResident)
		}
	})
}
