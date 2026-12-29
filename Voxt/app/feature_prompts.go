package main

import (
	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
)

func translateSettings(c *ui.Context, state *featurePromptViewState, actions featureActions, local *featureUI) {
	local.lang = state.Target.Value
	featureModelSelectRow(c, "tl-target", i18n.T("Translate into"), i18n.T("Translate into"), &local.lang, state.Target, actions.selectFeatureTarget)
	if state.TargetWarning {
		groupBlock(c, func() {
			notice(c, "tl-no-target", noticeWarn, i18n.T("Your prompt does not use {{TARGET_LANGUAGE}}, so this menu does nothing."), "", func() {
				if ui.Button(c.Key("tl-add-target"), i18n.T("Add {{TARGET_LANGUAGE}} to the prompt")).Clicked() {
					actions.addFeatureTargetVariable()
				}
			}, nil)
		})
	}
}
