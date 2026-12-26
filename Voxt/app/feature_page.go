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
	// custom shows what Lab changed about the polish.
	custom bool
}

// featureSettings is a feature's section of Settings: what is chosen, and its
// models. Its instructions, which are written, are in Lab; its keys in Shortcuts.
func featureSettings(c *ui.Context, state *featureViewState, choice modelChoiceViewState, actions interface {
	featureActions
	settingsMeetingActions
}, local *featureUI) {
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
	settingGroup(c, "", func() {
		switch state.Feature {
		case "transcribe":
			polishSetting(c, &state.Models.Cleanup, state.Customised, actions, local)
		case "translate":
			translateSettings(c, &state.Prompt, actions, local)
		}
	})
	if settingsSearchQuery == "" {
		featurePreview(c, state)
	}
	modelGroup(c, choice, actions)
	if !state.HideLab {
		settingsLabLink(c, state.Feature, actions)
	}
}

// settingsLabLink ends a feature's section with the way to its instructions.
func settingsLabLink(c *ui.Context, feature string, actions interface{ navigate(string) }) {
	settingGroup(c, "", func() {
		navRow(c, "open-lab", i18n.T("Instructions, dictionary and app rules"), "", i18n.T("Edit in Lab"), func() { actions.navigate("/lab-" + feature) })
	})
}
