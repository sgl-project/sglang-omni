package main

import (
	"slices"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
)

// endWordEdit is the word being chosen, or typed as text (custom).
type endWordEdit struct {
	sel, text      string
	custom, edited bool
}

// trEndWordRow draws the streaming speech model's end-word setting.
func trEndWordRow(c *ui.Context, state *featureEndWordViewState, actions featureActions, local *endWordEdit) {
	if state == nil {
		return
	}
	t := c.Theme()
	if state.Custom && !local.custom {
		local.custom, local.text = true, state.CustomText
	}
	if local.custom {
		local.sel = i18n.T("Custom…")
	} else {
		local.sel = state.Value
	}
	ui.Column(c.Key("tr-endword")).Gap(px(t, 6)).Children(func() {
		settingRow(c, "tr-endword-row", i18n.T("Say a word to stop"), i18n.T("Say this word and pause to stop recording. It is left out of the text. Works only with speech models that show text as you speak."), func() {
			options := make([]string, len(state.Options))
			for index, option := range state.Options {
				options[index] = option.Label
			}
			if !slices.Contains(options, local.sel) {
				local.sel = state.Value
			}
			if ui.Select(c.Key("tr-endword-sel"), &local.sel, options).Label(i18n.T("Say a word to stop")).Width(px(t, 180)).Changed() {
				for _, option := range state.Options {
					if option.Label != local.sel {
						continue
					}
					if option.Custom {
						local.custom, local.text = true, ""
						return
					}
					local.custom = false
					actions.setFeatureEndWord(option.Value)
					return
				}
			}
		})
		settingRow(c, "tr-endword-autokey", i18n.T("Press the app key only after the stop word"),
			i18n.T("Manual stop inserts text without pressing the app rule’s key. Set Return in an app rule to send."), func() {
				on := state.AutoKeyOnly
				if toggle(c.Key("tr-endword-autokey-switch"), &on).Label(i18n.T("Press the app key only after the stop word")).Changed() {
					actions.setFeatureEndWordAutoKeyOnly(on)
				}
			})
		if !local.custom {
			return
		}
		groupBlock(c, func() {
			input := ui.TextInput(c.Key("tr-endword-text"), &local.text).Placeholder("over").Label(i18n.T("Your word that stops the recording")).MaxWidth(px(t, 240))
			if input.Changed() {
				local.edited = true
			}
			if local.edited && (input.Submitted() || !input.Focused()) {
				local.edited = false
				actions.setFeatureEndWord(local.text)
			}
		})
	})
}
