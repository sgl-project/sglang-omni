package main

import (
	"slices"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
)

func featureModels(c *ui.Context, feature string, state *featureModelsViewState, actions featureActions, local *featureUI) {
	prefix := state.Prefix
	sectionTitleTip(c, i18n.T("Models"), i18n.T("Automatic uses the recommended speech model and your first language model. With no speech model installed, it uses a remote speech service you set up."))
	for _, item := range state.Before {
		featureModelNotice(c, prefix, item, actions)
	}
	featureModelSelectRow(c, prefix+"-asr", i18n.T("Speech recognition"), state.ASRLabel, &local.asr, &state.ASR, func(id string) {
		actions.selectFeatureModel(feature, "asr", id)
	})
	featureModelStatus(c, state.ASRStatus, actions)
	featureModelSelectRow(c, prefix+"-llm", i18n.T("Language model"), state.LLMLabel, &local.llm, &state.LLM, func(id string) {
		actions.selectFeatureModel(feature, "llm", id)
	})
	featureModelStatus(c, state.LLMStatus, actions)
	for _, item := range state.After {
		featureModelNotice(c, prefix, item, actions)
	}
}

// featureModelStatus keeps the model's actions beside its picker, which
// avoids a trip to Settings.
func featureModelStatus(c *ui.Context, state *featureModelStatusViewState, actions featureActions) {
	if state == nil {
		return
	}
	t := c.Theme()
	if state.Service == nil {
		ui.Row(c.Key(state.Key)).Gap(px(t, sp2)).AlignItems(ui.Center).Children(func() {
			caption(c, state.Text).Grow(1).MinWidth(0)
			modelActions(c, state.Actions, actions)
		})
		modelProgress(c, state.Key+"-progress", state.ModelID, state.Progress, state.Error, actions)
		return
	}
	service := state.Service
	ui.Row(c.Key(state.Key)).Gap(px(t, sp2)).AlignItems(ui.Center).Children(func() {
		statusDot(c, remoteDotColor(c, service.Status))
		caption(c, state.Text).Grow(1).MinWidth(0)
		if ghostButton(c.Key("edit"), service.EditLabel).Label(service.EditAccessibilityLabel).Clicked() {
			actions.openRemoteProvider(service.Kind, service.ID)
		}
	})
}

func trEnhance(c *ui.Context, state *featureCleanupViewState, actions featureActions) {
	sectionTitle(c, i18n.T("Clean-up"))
	enhance, cleanup, structure, when := state.Enhance, state.Cleanup, state.Structure, state.When.Value
	settingRowNoteTip(c, "tr-enhance", i18n.T("Clean up with a language model"),
		i18n.T("When off, or if the model fails, the text is typed as recognised."),
		i18n.T("Add a prompt to translate or reformat what you said."), func() {
			if ui.Switch(c.Key("tr-enhance-switch"), &enhance).Label(i18n.T("Clean up with a language model")).Changed() {
				actions.setFeatureEnhance(enhance)
			}
		})
	settingRow(c, "tr-cleanup", i18n.T("Basic clean-up"),
		i18n.T("Removes fillers and false starts, fixes punctuation, and turns spoken punctuation (\"comma\") into marks."), func() {
			if ui.Switch(c.Key("tr-cleanup-switch"), &cleanup).Label(i18n.T("Basic clean-up")).Disabled(!enhance).Changed() {
				actions.setFeatureCleanup(cleanup)
			}
		})
	settingRow(c, "tr-structure", i18n.T("Structure"),
		i18n.T("Makes lists and paragraphs when you dictate steps or a long text."), func() {
			if ui.Switch(c.Key("tr-structure-switch"), &structure).Label(i18n.T("Structure")).Disabled(!enhance).Changed() {
				actions.setFeatureStructure(structure)
			}
		})
	t, note := c.Theme(), ""
	for _, option := range state.When.Options {
		if option.Label == when {
			note = option.Note
		}
	}
	settingRowNoteTip(c, "tr-clean-when", i18n.T("When to clean up"),
		i18n.T("A language model on this Mac, or a clean-up that sends a picture, always waits until you stop."), note, func() {
			options := make([]string, len(state.When.Options))
			for index, option := range state.When.Options {
				options[index] = option.Label
			}
			// note (luojiaxuan): editable with the clean-up off too: an app's group can turn the clean-up on for it.
			if ui.Select(c.Key("tr-clean-when-sel"), &when, options).Label(i18n.T("When to clean up")).Width(px(t, 260)).Shrink(1).MinWidth(px(t, 160)).Changed() {
				for _, option := range state.When.Options {
					if option.Label == when {
						actions.setFeatureCleanWhen(option.Value)
					}
				}
			}
		})
	cleanStrategyPicture(c, state.When) // clean_strategy_view.go
	trFormatting(c, state, actions)
}

func trFormatting(c *ui.Context, state *featureCleanupViewState, actions featureActions) {
	t := c.Theme()
	sectionTitle(c, i18n.T("Formatting"))
	punctuation, spacing := state.Punctuation.Value, state.Spacing.Value
	settingRow(c, "tr-punctuation", i18n.T("Punctuation display"),
		i18n.T("Controls trailing punctuation at the end of each line without relying on a language model."), func() {
			options := make([]string, len(state.Punctuation.Options))
			for index, option := range state.Punctuation.Options {
				options[index] = option.Label
			}
			if ui.Select(c.Key("tr-punctuation-sel"), &punctuation, options).Label(i18n.T("Punctuation display")).Width(px(t, 260)).Shrink(1).MinWidth(px(t, 160)).Changed() {
				for _, option := range state.Punctuation.Options {
					if option.Label == punctuation {
						actions.setFeaturePunctuation(option.Value)
					}
				}
			}
		})
	settingRow(c, "tr-spacing", i18n.T("Spaces around numbers and English"),
		i18n.T("Off leaves existing spaces unchanged; otherwise adds or removes spaces between Chinese characters and numbers or English words without relying on a language model."), func() {
			options := make([]string, len(state.Spacing.Options))
			for index, option := range state.Spacing.Options {
				options[index] = option.Label
			}
			if ui.Select(c.Key("tr-spacing-sel"), &spacing, options).Label(i18n.T("Spaces around numbers and English")).Width(px(t, 260)).Shrink(1).MinWidth(px(t, 160)).Changed() {
				for _, option := range state.Spacing.Options {
					if option.Label == spacing {
						actions.setFeatureSpacing(option.Value)
					}
				}
			}
		})
}

func featureModelNoticeAction(actions featureActions, action string) {
	if action == "models" {
		actions.openFeatureSpeechModels()
		return
	}
	actions.openFeatureLanguageModels()
}

func featureModelNotice(c *ui.Context, prefix string, state featureModelNoticeViewState, actions featureActions) {
	kind := noticeInfo
	if state.Warning {
		kind = noticeWarn
	}
	notice(c, state.Key, kind, state.Text, "", func() {
		suffix := "llm"
		if state.Action == "models" {
			suffix = "models"
		}
		if ui.Button(c.Key(prefix+"-open-"+suffix), state.ActionLabel).Clicked() {
			featureModelNoticeAction(actions, state.Action)
		}
	}, nil)
}

func featureModelSelectRow(c *ui.Context, key, title, label string, value *string, state *featureSelectViewState, save func(string)) {
	t := c.Theme()
	help := ""
	if key == "llm-tl-first" {
		help = i18n.T("Used when the language model fails.")
	}
	if key == "tl-target" {
		help = i18n.T("Automatic is English, or Chinese when your main language is English.")
	}
	settingRow(c, key, title, help, func() {
		options := make([]string, len(state.Options))
		for index, option := range state.Options {
			options[index] = option.Label
		}
		if !slices.Contains(options, *value) {
			*value = state.Value
		}
		selectControl := ui.Select(c.Key(key+"-sel"), value, options).Label(label).Width(px(t, 260)).Shrink(1).MinWidth(px(t, 160)).Disabled(state.Disabled)
		if selectControl.Changed() {
			for _, option := range state.Options {
				if option.Label == *value {
					save(option.Value)
					return
				}
			}
		}
	})
}
