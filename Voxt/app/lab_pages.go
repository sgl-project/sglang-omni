package main

// A feature's page in Lab: the way to its settings, the chain Hear, Polish
// and Result, and the settings of the step that is chosen.

import (
	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
)

const (
	stepHear = iota
	stepPolish
	stepResult
)

// labFeatureBody is a feature's page. step draws what the chosen node has.
func labFeatureBody(c *ui.Context, lab *labViewState, feature, title, sub string, actions labNavigation, local *labLocalUI, head func(), step func(step int)) {
	t := c.Theme()
	labBody(c, title, sub, labColumnW, nil, func() {
		if head != nil {
			head()
		}
		at, ok := local.step[feature]
		if !ok {
			at = stepPolish
		}
		ui.Column(c).Gap(px(t, sp2)).Shrink(0).Children(func() {
			for _, f := range lab.Features {
				if f.Feature == feature {
					labChain(c, f.Steps, at, func(to int) { local.goTo(feature, to) })
				}
			}
			ui.Row(c).Wrap().GapX(px(t, 4)).AlignItems(ui.Center).PaddingX(px(t, 4)).Children(func() {
				note, page, path := i18n.T("Shortcut, models and language are in Settings."), title, "/settings/"+feature
				if feature == labTasks {
					note, page, path = i18n.T("The model for tasks is in Settings."), i18n.T("General"), "/settings/general"
				}
				caption(c, note).TextColor(tok(t).Text3)
				if ghostButton(c.Key("lab-in-settings"), i18n.T("Open Settings › %s", page)).FontSize(px(t, fsCaption)).PaddingY(0).Clicked() {
					actions.navigate(path)
				}
			})
		})
		step(at)
	})
}

// goTo chooses feature's step.
func (local *labLocalUI) goTo(feature string, step int) {
	if local.step == nil {
		local.step = map[string]int{}
	}
	local.step[feature] = step
}

// labChain is the three nodes; pick chooses the one whose settings show.
func labChain(c *ui.Context, steps [3]labStepViewState, at int, pick func(int)) {
	t := c.Theme()
	k, lab := tok(t), labColor(t)
	ui.Row(c.Key("lab-chain")).Gap(px(t, sp2)).AlignItems(ui.Stretch).Shrink(0).Label(i18n.T("Steps")).Children(func() {
		for i, step := range steps {
			if i > 0 {
				ui.Text(c, "→").FontSize(px(t, 15)).TextColor(k.Ink(.30)).AlignSelf(ui.Center).Shrink(0)
			}
			node := ui.ButtonBase(c.Key(i)).Label(step.Step + ": " + step.Title).Column().AlignItems(ui.Stretch).Justify(ui.Start).
				Grow(1).Basis(0).MinWidth(0).Padding(px(t, 12)).Gap(px(t, 6)).Radius(px(t, 10))
			cardFace(t, node, .04, .08)
			switch {
			case i == at:
				node.Background(lab.Alpha(.16)).Border(hairline, lab.Alpha(.7))
			case node.Hovered():
				node.Background(k.NodeHover)
			}
			node.Children(func() {
				ui.Row(c).AlignItems(ui.Center).Children(func() {
					caption(c, step.Step).Grow(1).MinWidth(0).SingleLine()
					if step.Changed {
						statusDot(c, lab)
					}
				})
				truncText(c, step.Title).FontWeight(600)
				truncText(c, step.Note).FontSize(px(t, fsCaption)).TextColor(k.Text2)
			})
			if node.Clicked() {
				pick(i)
			}
		}
	})
}

// labHear is what every feature's Hear step has; more adds the feature's own first.
func labHear(c *ui.Context, lab *labViewState, actions labActions, dialogs *labLocalUI, first, last func()) {
	settingGroup(c, "", func() {
		if first != nil {
			first()
		}
		navRow(c, "lab-hear-about", i18n.T("About the speech"), i18n.T("Context for hearing you, not a prompt for the language model. Correcting a meeting reads it too"), lab.About, func() { dialogs.sheet.edit(labAbout) })
		hints, title := lab.Hints, i18n.T("Use your dictionary as hints")
		settingRowNote(c, "lab-hints", title, i18n.T("The same for every feature"), func() {
			if toggle(c.Key("lab-hints-on"), &hints).Label(title).Changed() {
				actions.setDictionaryASRHints(hints)
			}
		})
		if last != nil {
			last()
		}
	})
}

func labFeature(c *ui.Context, state *featureViewState, lab *labViewState, actions interface {
	featureActions
	labActions
}, local *featureUI, dialogs *labLocalUI, test *labTestViewState, testForm *llmDebugUI) {
	labFeatureBody(c, lab, state.Feature, state.Title, state.LabNote, actions, dialogs, func() { keyNotice(c, state.KeyNotice, actions) }, func(step int) {
		for _, items := range [][]featureModelNoticeViewState{state.Models.Before, state.Models.After} {
			for _, item := range items {
				featureModelNotice(c, state.Prefix, item, actions)
			}
		}
		switch step {
		case stepHear:
			labHear(c, lab, actions, dialogs, nil, func() {
				if state.Feature == labTranscribe {
					trEndWordRow(c, state.Shortcuts.EndWord, actions, &local.endWord)
				}
			})
		case stepPolish:
			if test.Off {
				ui.Column(c).Gap(px(c.Theme(), sp2)).Shrink(0).Children(func() {
					settingGroup(c, "", func() { polishSetting(c, &state.Models.Cleanup, nil, actions, local) })
					groupNote(c, i18n.T("Nothing is sent to the AI while this is off: no rules, no dictionary. Your words are typed as heard."))
				})
				return
			}
			if state.Feature == labTranscribe {
				settingGroup(c, "", func() { polishTiming(c, &state.Models.Cleanup, actions) })
			}
			labInstructions(c, test, testForm, dialogs, nil, func(layer string) { labOpenLayer(test, layer, actions, dialogs) })
			labTest(c, test, testForm, actions.openFeatureLanguageModels, func() { actions.runLabTest(state.Feature) })
		case stepResult:
			if lab.HideApps {
				return
			}
			settingGroup(c, "", func() {
				navRow(c, "lab-then-key", i18n.T("Then press a key"), i18n.T("Such as Return, to send. Set in an app rule"), "", func() { actions.navigate("/app-enhancement") })
			})
		}
	})
}

func labMeetings(c *ui.Context, state settingsMeetingViewState, lab *labViewState, actions interface {
	settingsMeetingActions
	labActions
	openFeatureLanguageModels()
}, dialogs *labLocalUI, test *labTestViewState, testForm *llmDebugUI) {
	labFeatureBody(c, lab, labMeeting, i18n.T("Meetings"), i18n.T("Both sides of a call, then a summary"), actions, dialogs, nil, func(step int) {
		switch step {
		case stepHear:
			labHear(c, lab, actions, dialogs, nil, nil)
		case stepPolish:
			labInstructions(c, test, testForm, dialogs, func() {
				title := i18n.T("Instructions for")
				segmented(c.Key("lab-meeting-part"), &dialogs.sums, i18n.T("Correction"), i18n.T("Summary")).Label(title).FontWeight(400).Margin(0, px(c.Theme(), 4), 0, 0)
			}, func(layer string) { labOpenLayer(test, layer, actions, dialogs) })
			labTest(c, test, testForm, actions.openFeatureLanguageModels, func() { actions.runLabTest(labMeetingPart(dialogs)) })
		case stepResult:
			settingGroup(c, "", func() {
				navRow(c, "lab-goes", i18n.T("Where it goes"), "", i18n.T("Meetings"), func() { actions.navigate("/meetings") })
			})
		}
	})
}

// labMeetingPart is the part of a meeting whose instructions show.
func labMeetingPart(local *labLocalUI) string {
	if local.sums == 1 {
		return labSummary
	}
	return labCorrection
}

// labOpenLayer opens what a layer of the instructions is: its text in the
// sheet, or the page that has it.
func labOpenLayer(test *labTestViewState, layer string, actions labNavigation, local *labLocalUI) {
	for _, l := range test.Layers {
		if l.ID != layer {
			continue
		}
		if l.Edits != "" {
			local.sheet.edit(l.Edits)
		} else if layer == layerWords && l.OnlyPersonal {
			actions.openPersonalDictionary()
		} else if layer == layerWords {
			actions.navigate("/dictionary")
		} else {
			actions.navigate("/app-enhancement")
		}
	}
}

func labTasksPage(c *ui.Context, state settingsTasksViewState, lab *labViewState, actions interface {
	settingsTasksActions
	labActions
}, dialogs *labLocalUI, local *settingsTasksLocalUI) {
	labFeatureBody(c, lab, labTasks, i18n.T("Tasks"), i18n.Platform("Speak a task, and it works in a folder on your Mac", "Speak a task, and it works in a folder on your PC"), actions, dialogs, nil, func(step int) {
		switch step {
		case stepHear:
			labHear(c, lab, actions, dialogs, nil, nil)
		case stepPolish:
			settingGroup(c, "", func() { tasksSettings(c, state, actions, local) })
		case stepResult:
			settingGroup(c, "", func() {
				navRow(c, "lab-goes", i18n.T("Where it goes"), "", i18n.T("Tasks"), func() { actions.navigate(tasksPath) })
			})
		}
	})
}

// labExperiments are what is not settled yet.
func labExperiments(c *ui.Context, state settingsExperimentalViewState, actions settingsExperimentalActions, form *settingsForm) {
	labBody(c, i18n.T("Experiments"), i18n.T("Not settled yet. They may change or go away"), labColumnW, nil, func() {
		settingGroup(c, "", func() {
			labSessions(c, state, actions, &form.settingsExperimentalLocalUI)
		})
		if state.SGLive != nil {
			sgliveSettings(c, *state.SGLive, actions)
		}
		ui.Link(c.Key("lab-tell-us"), i18n.T("Tell us how they work for you"), issuesURL).AlignSelf(ui.Start)
	})
}
