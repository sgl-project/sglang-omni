package main

// A remote language model's Thinking and extra parameters; the other
// parameters are in the settings file only. Capabilities, choices and
// display text arrive in view state; genForm remains local widget state.

import (
	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
)

func remoteGenerationFields(c *ui.Context, state *remoteGenerationViewState, form *genForm) {
	t := c.Theme()
	num := func(key, title, placeholder string, value *string) {
		fieldInfo(c, title, "", func() {
			ui.TextInput(c.Key(key), value).Placeholder(placeholder).Label(title)
		})
	}
	if len(state.ThinkOptions) > 0 {
		fieldInfo(c, i18n.T("Thinking"), "", func() {
			ui.Row(c).Gap(px(t, sp2)).AlignItems(ui.Center).Wrap().Children(func() {
				ui.Select(c.Key("gen-think"), &form.think, remoteOptionTitles(state.ThinkOptions)).Label(i18n.T("Thinking")).Width(px(t, 240))
				thinking := remoteOptionValue(state.ThinkOptions, form.think)
				switch thinking {
				case "effort":
					if len(state.EffortOptions) == 0 {
						ui.TextInput(c.Key("gen-effort"), &form.effort).Placeholder(i18n.T("e.g. low")).Label(i18n.T("Effort")).Width(px(t, 160))
					} else {
						effort := state.EffortSelection
						if ui.Select(c.Key("gen-effort"), &effort, remoteOptionTitles(state.EffortOptions)).Label(i18n.T("Effort")).Width(px(t, 180)).Changed() {
							form.effort = remoteOptionValue(state.EffortOptions, effort)
						}
					}
				case "budget":
					ui.TextInput(c.Key("gen-budget"), &form.budget).Placeholder(i18n.T("Budget tokens")).Label(i18n.T("Budget tokens")).Width(px(t, 160))
				}
			})
		})
		thinking := remoteOptionValue(state.ThinkOptions, form.think)
		if thinking == "on" || thinking == "effort" || thinking == "budget" {
			fieldInfo(c, i18n.T("Off for short inputs"), "", func() {
				toggle(c.Key("gen-short"), &form.shortOff).Label(i18n.T("Off for short inputs"))
			})
			if form.shortOff {
				num("gen-short-under", i18n.T("Fewer characters than"), state.ShortUnderPlaceholder, &form.shortUnder)
			}
		}
	}
	if state.ShowExtraBody {
		title := i18n.T("Extra request parameters (JSON)")
		fieldInfo(c, title, i18n.T("A JSON object merged into the request. Its keys override Voxt's, nested objects are merged, and null leaves a field out."), func() {
			ui.TextArea(c.Key("gen-extra"), &form.extraBody).Label(title).Placeholder(state.ExtraBodyExample).MinHeight(px(t, 72))
		})
	}
}

func remoteOptionTitles(options []remoteOptionViewState) []string {
	titles := make([]string, len(options))
	for index, option := range options {
		titles[index] = option.Title
	}
	return titles
}

func remoteOptionValue(options []remoteOptionViewState, title string) string {
	for _, option := range options {
		if option.Title == title {
			return option.Value
		}
	}
	return ""
}
