package main

import (
	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
)

// featureUI is a feature page's widget-local state.
type featureUI struct {
	asr, llm string
	svcSeen  string
	lang     string

	endWord endWordEdit
}

// featureSettings is a feature's section of Settings: its shortcut, what is
// chosen, its models, and its instructions (labFeature).
func featureSettings(c *ui.Context, state *featureViewState, choice modelChoiceViewState, lab *labViewState, test *labTestViewState, actions interface {
	featureActions
	settingsMeetingActions
	labActions
}, local *featureUI, dialogs *labLocalUI, form *llmDebugUI) {
	keyNotice(c, state.KeyNotice, actions)
	featureShortcutRows(c, state.Shortcuts, actions)
	for _, items := range [][]featureModelNoticeViewState{state.Models.Before, state.Models.After} {
		for _, item := range items {
			featureModelNotice(c, state.Prefix, item, actions)
		}
	}
	if !state.Shortcuts.HotkeysInstalled && state.Shortcuts.NoTapNotice != "" {
		pageNotice(c, state.Prefix+"-no-tap", noticeWarn, i18n.T("The shortcut doesn’t work yet"), state.Shortcuts.NoTapNotice, func() {
			if ui.Button(c.Key("open-perms"), i18n.T("Open Permissions")).Clicked() {
				actions.openFeaturePermissions()
			}
		})
	}
	switch state.Feature {
	case labTranscribe:
		ui.Column(c).Gap(px(c.Theme(), sp2)).Shrink(0).Children(func() {
			settingGroup(c, "", func() {
				polishSetting(c, &state.Models.Cleanup, actions)
				if !test.Off {
					polishTiming(c, &state.Models.Cleanup, actions)
				}
			})
			if test.Off && settingsSearchQuery == "" {
				groupNote(c, i18n.T("Nothing is sent to the LLM while this is off: no rules, no dictionary. Your words are typed as heard."))
			}
		})
	case "translate":
		settingGroup(c, "", func() { translateSettings(c, &state.Prompt, actions, local) })
	}
	settingGroup(c, "", func() { featureCardSetting(c, state, actions) })
	if settingsSearchQuery == "" {
		featurePreview(c, state)
	}
	modelGroup(c, choice, actions)
	labFeature(c, state, lab, actions, local, dialogs, test, form)
}
