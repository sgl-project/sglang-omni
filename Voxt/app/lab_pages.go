package main

// What a feature's section of Settings has below its models: the hints for
// hearing, the instructions with their test, and the experiments.

import (
	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
)

// The switch is shared, but the speech models do not share a term limit.
func speechHintLimits() string {
	return i18n.T("Voxt starts with the most recently edited terms. Local Qwen3-ASR limits the list by count (1.7B: 500 terms, 0.6B: 30 terms) and length (about 8000 characters). For Meta Muse, Voxt allows about 100 tokens in total, so longer terms leave room for fewer.")
}

// labHear is what every feature hears with; last adds the feature's own.
func labHear(c *ui.Context, lab *labViewState, actions labActions, dialogs *labLocalUI, last func()) {
	settingGroup(c, i18n.T("Hear"), func() {
		navRow(c, "lab-hear-about", i18n.T("About the speech"), i18n.T("Shared by Transcribe, Translate, Rewrite, Meetings and Vocode. Goes to the speech model as context, not to the language model"), lab.About, func() { dialogs.sheet.edit(labAbout) })
		hints, title := lab.Hints, i18n.T("Let speech recognition use your dictionary terms")
		settingRowNoteTip(c, "lab-hints", title, speechHintLimits(), i18n.T("Transcribe, Translate, Rewrite, Meetings and Vocode share this switch. Speech models that support hints get enabled terms, newest edits first. They never get your personal dictionary."), func() {
			if toggle(c.Key("lab-hints-on"), &hints).Label(title).Disabled(lab.DictionaryOff).Changed() {
				actions.setDictionaryASRHints(hints)
			}
		})
		if last != nil {
			last()
		}
	})
}

// labPolish is a feature's instructions and their test, where the search in
// Settings finds them; trailing goes beside the instructions' title.
func labPolish(c *ui.Context, test *labTestViewState, form *llmDebugUI, actions interface {
	labActions
	openFeatureLanguageModels()
}, dialogs *labLocalUI, feature string, trailing func()) {
	names := []string{i18n.T("Instructions"), i18n.T("Show the full text")}
	for _, layer := range test.Layers {
		names = append(names, layer.Title)
	}
	if settingsSearchShows(names...) {
		labInstructions(c, test, form, dialogs, trailing, func(layer string) { labOpenLayer(test, layer, actions, dialogs) })
	}
	if settingsSearchShows(i18n.T("Test")) {
		labTest(c, test, form, actions.openFeatureLanguageModels, func() { actions.runLabTest(feature) })
	}
}

// labFeature is what follows a voice feature's models in its section.
func labFeature(c *ui.Context, state *featureViewState, lab *labViewState, actions interface {
	featureActions
	labActions
}, local *featureUI, dialogs *labLocalUI, test *labTestViewState, form *llmDebugUI) {
	labHear(c, lab, actions, dialogs, func() {
		if state.Feature == labTranscribe {
			trEndWordRow(c, state.Shortcuts.EndWord, actions, &local.endWord)
		}
	})
	if !test.Off {
		labPolish(c, test, form, actions, dialogs, state.Feature, nil)
	}
	if !lab.HideApps {
		settingGroup(c, "", func() {
			navRow(c, "lab-then-key", i18n.T("Then press a key"), i18n.T("Such as Return, to send. Set in an app rule"), "", func() { actions.navigate(appRulesPath) })
		})
	}
}

// labMeetings is what follows the meetings' models in their section.
func labMeetings(c *ui.Context, lab *labViewState, actions interface {
	labActions
	openFeatureLanguageModels()
}, dialogs *labLocalUI, test *labTestViewState, form *llmDebugUI) {
	labHear(c, lab, actions, dialogs, nil)
	labPolish(c, test, form, actions, dialogs, labMeetingPart(dialogs), func() {
		title := i18n.T("Instructions for")
		segmented(c.Key("lab-meeting-part"), &dialogs.sums, i18n.T("Correction"), i18n.T("Summary")).Label(title).FontWeight(400).Margin(0, px(c.Theme(), 4), 0, 0)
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
			actions.navigate(appRulesPath)
		}
	}
}

// labExperiments are what is not settled yet.
func labExperiments(c *ui.Context, state settingsExperimentalViewState, actions settingsExperimentalActions, local *settingsExperimentalLocalUI) {
	settingGroup(c, "", func() { labSessions(c, state, actions, local) })
	if state.GazeAvailable {
		settingGroup(c, "", func() {
			title := i18n.T("SG Live gaze assistance")
			settingRowNoteTip(c, "ex-gaze", title, i18n.T("When SGLive opens, the camera estimates where you look. Follow the dots once. The same camera and display reuse your calibration. Use Recalibrate in the gaze panel if needed."), i18n.T("Camera images stay on this device. The selected model may receive your current and previous gaze locations. Changing this setting closes an open SGLive bar."), func() {
				if toggle(c.Key("ex-gaze-switch"), &local.gazeOn).Label(title).Changed() {
					actions.setSGLiveGaze(local.gazeOn)
				}
			})
		})
		caption(c, i18n.T("When SGLive opens, the camera estimates where you look. Follow the dots once. The same camera and display reuse your calibration. Use Recalibrate in the gaze panel if needed."))
	}
	if state.SGLive != nil {
		sgliveSettings(c, *state.SGLive, actions)
	}
	if settingsSearchQuery == "" {
		ui.Link(c.Key("lab-tell-us"), i18n.T("Tell us how they work for you"), issuesURL).AlignSelf(ui.Start)
	}
}
