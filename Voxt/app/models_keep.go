package main

// The speech models' settings in Settings → Models: the backend of the models
// to download, and how long a loaded model is kept. Runtime idle timers and the
// saved settings are owned by models_controller.go.

import (
	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
)

// modelsChoice is what a select shows, and the setting it shows it for.
type modelsChoice struct{ selected, shownFor string }

func modelsBackend(c *ui.Context, state *modelsAdvancedViewState, actions modelsActions, local *modelsLocalUI) {
	title := i18n.T("Backend")
	help := i18n.T("MLX also needs NVIDIA's CUDA libraries. Voxt downloads them with your first MLX model and deletes them with the last.")
	settingRowNoteTip(c, "models-backend", title, help, i18n.T("Which models are listed below"), func() {
		modelsSelect(c, "models-backend-select", title, state, &local.modelBackend, actions.setModelsBackend)
	})
}

func keepModelsLoaded(c *ui.Context, state *modelsAdvancedViewState, actions modelsActions, local *modelsLocalUI) {
	title := i18n.T("Keep speech models loaded")
	help := i18n.T("Loaded models start at once but keep using memory. Automatic unloads them after 10 minutes unused.")
	settingRowNoteTip(c, "models-keep", title, help, i18n.T("Faster first word, uses memory"), func() {
		modelsSelect(c, "models-keep-select", title, state, &local.modelKeep, actions.setModelsKeepLoaded)
	})
}

func modelsSelect(c *ui.Context, key, title string, state *modelsAdvancedViewState, choice *modelsChoice, save func(value string)) {
	t := c.Theme()
	// The label follows the setting and the language, unless a choice of this
	// select is on its way to the setting.
	if want := state.Value + "\x00" + state.Locale; choice.shownFor != want {
		choice.selected, choice.shownFor = state.Selection, want
	}
	options := make([]string, len(state.Options))
	for index, option := range state.Options {
		options[index] = option.Label
	}
	if ui.Select(c.Key(key), &choice.selected, options).Label(title).Width(px(t, 200)).Shrink(1).MinWidth(px(t, 140)).Changed() {
		for _, option := range state.Options {
			if option.Label == choice.selected {
				choice.shownFor = option.Value + "\x00" + state.Locale
				save(option.Value)
				break
			}
		}
	}
}
