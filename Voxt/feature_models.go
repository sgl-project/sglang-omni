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
	if state.Fallback != nil {
		featureModelSelectRow(c, prefix+"-fallback", i18n.T("Fallback model"), i18n.T("Fallback language model for Translate"), &local.fallback, state.Fallback, actions.selectFeatureFallback)
	}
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
	enhance, cleanup, structure, whileSpeaking := state.Enhance, state.Cleanup, state.Structure, state.WhileSpeaking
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
	settingRow(c, "tr-while-speaking", i18n.T("Clean up while you speak"),
		i18n.T("Sends each finished sentence to the language model as you speak, so the text is ready sooner after you stop, at the cost of more requests. Not with a language model on this Mac. When off, the clean-up waits until you stop."), func() {
			// note (luojiaxuan): editable with the clean-up off too: an app's group can turn the clean-up on for it.
			if ui.Switch(c.Key("tr-while-speaking-switch"), &whileSpeaking).Label(i18n.T("Clean up while you speak")).Changed() {
				actions.setFeatureCleanWhileSpeaking(whileSpeaking)
			}
		})
	if state.PrefillShown {
		// Offered only when the language model's server passed its prefill check (remote_prefill.go).
		prefill := state.Prefill
		settingRow(c, "tr-prefill", i18n.T("Prefill while you speak"), i18n.T("Every few seconds, sends what you have said so far for the language model to read without answering. The clean-up runs once you stop, with less left to read. Turns off Clean up while you speak."), func() {
			if ui.Switch(c.Key("tr-prefill-switch"), &prefill).Label(i18n.T("Prefill while you speak")).Changed() {
				actions.setFeaturePrefillWhileSpeaking(prefill)
			}
		})
	}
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
	if key == "tl-fallback" {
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
