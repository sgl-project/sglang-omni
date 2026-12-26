package main

import (
	"slices"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
)

// featureModelStatus keeps the model's actions beside its picker, which
// avoids a trip to Settings.
func featureModelStatus(c *ui.Context, state *featureModelStatusViewState, actions featureActions) {
	if state != nil {
		groupBlock(c, func() { featureModelStatusLine(c, state, actions) })
	}
}

func featureModelStatusLine(c *ui.Context, state *featureModelStatusViewState, actions featureActions) {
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

func polishSetting(c *ui.Context, state *featureCleanupViewState, customised []featureCustomisedViewState, actions featureActions, local *featureUI) {
	enhance := state.Enhance
	title := i18n.T("AI polish")
	settingRowWith(c, "tr-enhance", title, i18n.T("Your AI service tidies the text. If it’s slow or fails, your words are typed as heard. Esc stops waiting"), i18n.T("Removes ums and false starts, adds punctuation"), func() {
		if len(customised) == 0 {
			return
		}
		link := ui.Link(c.Key("tr-own"), i18n.T("Customised"), "").FontSize(px(c.Theme(), fsCaption)).TextColor(labColor(c.Theme())).AlignSelf(ui.Start)
		if link.Clicked() {
			local.custom = !local.custom
		}
		customisedPopover(c, link, customised, local, func(layer string) { actions.openLabLayer("transcribe", layer) })
	}, func() {
		if toggle(c.Key("tr-enhance-switch"), &enhance).Label(title).Changed() {
			actions.setFeatureEnhance(enhance)
		}
	})
}

// customisedPopover lists what Lab changed; choosing one goes to it there.
func customisedPopover(c *ui.Context, anchor ui.Element, items []featureCustomisedViewState, local *featureUI, open func(layer string)) {
	t := c.Theme()
	k := tok(t)
	ui.PopoverBase(c.Key("tr-custom"), anchor, &local.custom, func(panel ui.Element) {
		panel.Column().Width(px(t, 340)).Padding(px(t, sp3), px(t, 14)).Radius(px(t, radiusCard)).Background(k.PopWindow).Margin(px(t, sp2), 0, 0, 0).
			Border(hairline, k.PopLine).Shadow(0, 14, 40, 0, k.Shade(.5)).Label(i18n.T("Customised in Lab"))
		ui.Text(c, i18n.T("Customised in Lab")).FontWeight(600)
		caption(c, i18n.T("These change what you get here")).Margin(px(t, 2), 0, px(t, 6), 0)
		for i, item := range items {
			row := ui.ButtonBase(c.Key(i)).Label(item.Text).Justify(ui.Start).AlignItems(ui.Start).MinHeight(px(t, 28)).Padding(px(t, 5), px(t, 6)).Gap(px(t, 6)).Radius(px(t, 5))
			text, next := k.Text, k.Text3
			if row.Hovered() {
				row.Background(k.Accent)
				text, next = k.OnAccent, k.OnAccent
			}
			row.Children(func() {
				ui.Box(c).Size(px(t, 6), px(t, 6)).Radius(px(t, 3)).Background(labColor(t)).Margin(px(t, 6), 0, 0, 0).Shrink(0)
				ui.Text(c, item.Text).TextColor(text).LineHeight(1.4).Grow(1).MinWidth(0)
				ui.Text(c, "›").TextColor(next).Shrink(0)
			})
			if row.Clicked() {
				local.custom = false
				open(item.Layer)
			}
		}
	})
}

func polishTiming(c *ui.Context, state *featureCleanupViewState, actions featureActions) {
	cleanup, structure, when := state.Cleanup, state.Structure, state.When.Value
	note := ""
	for _, option := range state.When.Options {
		if option.Label == when {
			note = option.Note
		}
	}
	settingRowNoteTip(c, "tr-clean-when", i18n.T("When it polishes"),
		i18n.T("A language model on this Mac, or a clean-up that sends a picture, always waits until you stop."), note, func() {
			options, selected := make([]string, len(state.When.Options)), 0
			for index, option := range state.When.Options {
				options[index] = option.Label
				if option.Label == when {
					selected = index
				}
			}
			// note (luojiaxuan): editable with the clean-up off too: an app's group can turn the clean-up on for it.
			if segmentedSome(c.Key("tr-clean-when-sel"), &selected, options, nil, nil).Label(i18n.T("When it polishes")).Changed() {
				actions.setFeatureCleanWhen(state.When.Options[selected].Value)
			}
		})
	settingRow(c, "tr-cleanup", i18n.T("Voxt’s clean-up rules"),
		i18n.T("Take out ums and false starts, and add punctuation. Turn them off to send only your own rules."), func() {
			if toggle(c.Key("tr-cleanup-switch"), &cleanup).Label(i18n.T("Voxt’s clean-up rules")).Changed() {
				actions.setFeatureCleanup(cleanup)
			}
		})
	settingRow(c, "tr-structure", i18n.T("Paragraphs and lists"),
		i18n.T("Makes lists and paragraphs when you dictate steps or a long text."), func() {
			if toggle(c.Key("tr-structure-switch"), &structure).Label(i18n.T("Paragraphs and lists")).Changed() {
				actions.setFeatureStructure(structure)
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
	pageNotice(c, state.Key, kind, state.Text, state.Note, func() {
		suffix := "llm"
		if state.Action == "models" {
			suffix = "models"
		}
		if ui.Button(c.Key(prefix+"-open-"+suffix), state.ActionLabel).Clicked() {
			featureModelNoticeAction(actions, state.Action)
		}
	})
}

func featureModelSelectRow(c *ui.Context, key, title, label string, value *string, state *featureSelectViewState, save func(string)) {
	help := state.Note
	if key == "llm-tl-first" {
		help = i18n.T("Used when the language model fails.")
	}
	if key == "tl-target" {
		help = i18n.T("Automatic translates your main language into the first of your other languages, and those into your main language. With no other languages, it uses English, or Chinese when your main language is English.")
	}
	row := settingRow
	if key == "tl-target" { // Languages you use, below, says the short of it
		row = settingRowTip
	}
	row(c, key, title, help, func() {
		featureSelect(c, key, label, value, state, save)
	})
}

// featureSelect is the menu of a featureModelSelectRow.
func featureSelect(c *ui.Context, key, label string, value *string, state *featureSelectViewState, save func(string)) {
	t := c.Theme()
	options := make([]string, len(state.Options))
	for index, option := range state.Options {
		options[index] = option.Label
	}
	if !slices.Contains(options, *value) {
		*value = state.Value
	}
	if !ui.Select(c.Key(key+"-sel"), value, options).Label(label).Width(px(t, 260)).Shrink(1).MinWidth(px(t, 160)).Disabled(state.Disabled).Changed() {
		return
	}
	for _, option := range state.Options {
		if option.Label == *value {
			save(option.Value)
			return
		}
	}
}
