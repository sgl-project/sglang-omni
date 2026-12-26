package main

// The chain on a feature's Lab page: Hear, Polish and Result as they are now.

import (
	"cmp"
	"slices"
	"strings"

	"github.com/sgl-project/sglang-omni/Voxt/internal/compose"
	"github.com/sgl-project/sglang-omni/Voxt/internal/hotkey"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

// The features with a page in Lab.
const (
	labTranscribe = hotkey.Transcribe
	labAsk        = hotkey.Rewrite
	labMeeting    = settings.HideMeetings
	labTasks      = "tasks"
)

// labStepOf is the node a change (buildLabChanges) belongs to.
var labStepOf = map[string]int{
	"asr": 0, "endword": 0, "hints": 0, "livespeakers": 0, "speakers": 0, "powersaving": 0,
	"autosummary": 2, "sessions": -1,
}

func labSteps(translator *i18n.Translator, input labViewStateInput, feature string, changes []labChangeViewState) [3]labStepViewState {
	prefs, model := input.Settings, input.Models[feature]
	missing := translator.T("Not set up")
	hear := labStepViewState{Step: translator.T("Hear"), Title: shortModel(cmp.Or(model.ASR, missing)), Note: translator.T("Sound to words")}
	polish := labStepViewState{Step: translator.X("Lab step", "Polish"), Title: shortModel(cmp.Or(model.LLM, missing))}
	result := labStepViewState{Step: translator.T("Result"), Title: translator.T("Typed where you are"), Note: translator.T("Or a card")}
	card := prefs.Features.ShowsCard(feature)
	off, onlyInApps := labPolishOff(prefs, input.Groups, feature)
	if off {
		polish.Title, polish.Note = translator.T("Off"), translator.T("Typed as heard")
	} else if onlyInApps {
		polish.Title = translator.T("Only in some apps")
	}
	switch feature {
	case hotkey.Translate:
		target := session.TranslateTarget(prefs, translator.Locale(), "")
		result.Title = translator.T("Typed in %s", compose.LanguageName(target, translator.Locale()))
	case hotkey.Rewrite:
		polish.Step = translator.X("Lab step", "Answer")
	case settings.HideMeetings:
		polish.Step = translator.T("Correct and summarise")
		switch {
		case prefs.Features.Meeting.LiveSpeakers:
			hear.Note = translator.T("Speakers as they speak")
		case prefs.Features.Meeting.Speakers:
			hear.Note = translator.T("Speakers after")
		default:
			hear.Note = translator.T("Speakers not told apart")
		}
		result.Title, result.Note = translator.T("Meetings page"), translator.T("Summary when it ends")
		if prefs.Features.Meeting.NoAutoSummary {
			result.Note = translator.T("Summary when you ask")
		}
	case labTasks:
		polish.Step, polish.Note = translator.X("Lab step", "Work"), translator.T("Works in %s", input.TaskFolder)
		result.Title, result.Note = translator.T("Tasks page"), translator.T("Waits for you to check")
	}
	if card {
		result.Title, result.Note = translator.T("Shown in a card"), translator.T("Or typed where you are")
	}
	if feature != labTasks && !off {
		instructions := feature
		if feature == settings.HideMeetings {
			instructions = labCorrection // the first list its page shows
		}
		sent := 0
		for _, layer := range buildLabLayers(translator, labLayersInput{Settings: prefs, Feature: instructions, Terms: input.Terms}) {
			if !layer.Unsent {
				sent++
			}
		}
		polish.Note = translator.N(sent, "%d layer sent", "%d layers sent", sent)
		if n := labRules(prefs, input.Groups, feature); n > 0 {
			polish.Note = translator.T("%s, plus %s", polish.Note, translator.N(n, "%d app rule", "%d app rules", n))
		}
	}
	steps := [3]labStepViewState{hear, polish, result}
	for i := range steps {
		steps[i].Changed = slices.ContainsFunc(changes, func(change labChangeViewState) bool {
			name, ok := strings.CutPrefix(change.ID, feature+".")
			if !ok || change.Feature != feature {
				return false
			}
			step, ok := labStepOf[name]
			if !ok {
				step = 1
			}
			return step == i
		})
	}
	return steps
}

// shortModel is a model's name without its size, which its own page has.
func shortModel(name string) string {
	name, _, _ = strings.Cut(name, " (")
	return name
}
