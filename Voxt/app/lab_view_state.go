package main

// Lab's view state: how each feature hears, polishes and delivers in one line, and what the user changed from Voxt's defaults.

import (
	"cmp"
	"slices"
	"strings"
	"unicode/utf8"

	"github.com/sgl-project/sglang-omni/Voxt/internal/appctx"
	"github.com/sgl-project/sglang-omni/Voxt/internal/hotkey"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
	"github.com/sgl-project/sglang-omni/Voxt/internal/uitext"
)

// labChangeViewState is one setting that is not Voxt's default.
type labChangeViewState struct {
	ID      string `json:"id"`      // "transcribe.when", which revertLabChange knows
	Feature string `json:"feature"` // the feature it changes, "" for a setting only the settings file has
	Path    string `json:"path"`    // the page it is on
	Where   string `json:"where"`   // "Transcribe", or that it is in the settings file
	Text    string `json:"text"`    // "When to polish: After you stop"
}

type labFeatureViewState struct {
	Feature string `json:"feature"`
	Title   string `json:"title"`
	// Note says what the feature does its own way, or where its text goes when that is nothing.
	Note    string `json:"note"`
	Changed bool   `json:"changed,omitempty"`
	// Steps are Hear, Polish and Result as they are now.
	Steps [3]labStepViewState `json:"steps"`
}

// labStepViewState is one node of a feature's chain.
type labStepViewState struct {
	Step    string `json:"step"`
	Title   string `json:"title"`
	Note    string `json:"note"`
	Changed bool   `json:"changed,omitempty"`
}

type labViewState struct {
	Features []labFeatureViewState `json:"features"`
	// Hears and Polishes are the models the features use now, one entry for
	// each model.
	Hears    []labModelUse `json:"hears"`
	Polishes []labModelUse `json:"polishes"`
	Words    string        `json:"words"`
	Notes    string        `json:"notes"`
	About    string        `json:"about"`
	// AboutUnused: every feature's speech model takes no hint.
	AboutUnused bool   `json:"about_unused,omitempty"`
	Rules       string `json:"rules"`
	HideApps    bool   `json:"hide_apps,omitempty"`
	// Hints: the speech models get the dictionary's words.
	Hints   bool                 `json:"hints"`
	Changes []labChangeViewState `json:"changes,omitempty"`
	Title   string               `json:"changes_title,omitempty"`
}

// labModels are the names of the models a feature uses now, "" for none.
type labModels struct {
	ASR string `json:"asr"`
	LLM string `json:"llm"`
}

// labModelUse is a model and the features that use it, "" when all do.
type labModelUse struct {
	Name     string `json:"name"`
	Features string `json:"features,omitempty"`
}

type labViewStateInput struct {
	Settings settings.Settings
	Models   map[string]labModels
	Words    int
	Groups   []appctx.Group
	Terms    []store.Term
	// SpeechContextUnused: every feature's speech model takes no hint.
	SpeechContextUnused bool
	// TaskFolder is where tasks work
	TaskFolder string
}

func buildLabViewState(translator *i18n.Translator, input labViewStateInput) labViewState {
	prefs := input.Settings
	state := labViewState{AboutUnused: input.SpeechContextUnused, HideApps: prefs.Features.IsHidden(settings.HideAppEnhancement), Changes: buildLabChanges(translator, prefs, input.Models)}
	state.Hints = prefs.Dictionary.ASRHints
	none := translator.X("setting left empty", "None")
	state.Words = translator.N(input.Words, "%d word", "%d words", input.Words)
	used := prefs.Dictionary.Enabled && (prefs.Dictionary.Glossary || prefs.Dictionary.ASRHints)
	if !used {
		state.Words = translator.T("Off")
	} else if input.Words == 0 {
		state.Words = none
	}
	state.Words = dictionaryInUse(translator, prefs, state.Words, used && input.Words > 0)
	state.Notes, state.About = "", firstWords(prefs.Dictionary.SpeechContext, 26)
	if notes := strings.TrimSpace(prefs.Dictionary.Notes); notes != "" {
		lines := strings.Count(notes, "\n") + 1
		state.Notes = translator.N(lines, "%d line", "%d lines", lines)
	}
	if state.Notes == "" {
		state.Notes = none
	} else if session.PromptDictionary(prefs) == "" {
		state.Notes = translator.T("Off")
	}
	if state.About == "" {
		state.About = none
	}
	switch n := len(input.Groups); {
	case !prefs.AppEnhancement.Enabled:
		state.Rules = translator.T("Off")
	case n == 0:
		state.Rules = none
	default:
		state.Rules = translator.N(n, "%d rule", "%d rules", n)
	}
	if n := len(state.Changes); n > 0 {
		state.Title = translator.N(n, "You changed %d thing from Voxt’s defaults", "You changed %d things from Voxt’s defaults", n)
	}
	for _, page := range labFeaturePages {
		feature := page.path[len("/lab-"):]
		if prefs.Features.IsHidden(feature) {
			continue
		}
		state.Features = append(state.Features, buildLabFeature(translator, input, feature, state.Changes))
	}
	state.Hears = labModelUses(translator, input, func(_ string, model labModels) (string, bool) { return model.ASR, true })
	state.Polishes = labModelUses(translator, input, func(feature string, model labModels) (string, bool) {
		return model.LLM, feature != hotkey.Transcribe || prefs.Features.Transcribe.Enhance
	})
	return state
}

// labModelUses groups the features by the model that pick names, without
// those that pick says use none. Tasks is left out: its model works on its
// own, and polishes nothing.
func labModelUses(translator *i18n.Translator, input labViewStateInput, pick func(string, labModels) (string, bool)) []labModelUse {
	var uses []labModelUse
	features := map[string][]string{}
	for _, page := range labFeaturePages {
		feature := page.path[len("/lab-"):]
		if feature == labTasks || input.Settings.Features.IsHidden(feature) {
			continue
		}
		name, used := pick(feature, input.Models[feature])
		if !used {
			continue
		}
		name, _, _ = strings.Cut(name, " (") // "(8bit)" is on the Models page
		name = cmp.Or(name, translator.T("Not set up"))
		if features[name] == nil {
			uses = append(uses, labModelUse{Name: name})
		}
		features[name] = append(features[name], pageTitleFor(translator, "/"+feature))
	}
	if len(uses) == 0 {
		return []labModelUse{{Name: translator.T("Not set up")}}
	}
	if len(uses) > 1 {
		for i := range uses {
			uses[i].Features = strings.Join(features[uses[i].Name], translator.T(", "))
		}
	}
	return uses
}

// dictionaryInUse is what a Dictionary row says: words, and the personal
// dictionary too when requests carry it, so that the row is not "Off" or
// "None" while one of the two is in use.
func dictionaryInUse(translator *i18n.Translator, prefs settings.Settings, words string, wordsInUse bool) string {
	switch personal := strings.TrimSpace(session.PromptDictionary(prefs)) != ""; {
	case personal && wordsInUse:
		return translator.T("%s and personal dictionary", words)
	case personal:
		return translator.T("Personal dictionary")
	}
	return words
}

func buildLabFeature(translator *i18n.Translator, input labViewStateInput, feature string, changes []labChangeViewState) labFeatureViewState {
	prefs := input.Settings
	state := labFeatureViewState{Feature: feature, Title: pageTitleFor(translator, "/"+feature)}
	if feature == labTasks {
		state.Note = translator.T("Works in %s", input.TaskFolder)
		state.Steps = labSteps(translator, input, feature, changes)
		return state
	}
	result := translator.T("Typed at your cursor")
	switch feature {
	case hotkey.Rewrite:
		result = translator.T("Replaces the selection")
	case settings.HideMeetings:
		result = translator.T("Kept on the Meetings page")
	}
	if prefs.Features.ShowsCard(feature) {
		result = translator.T("Shown in a card")
	}
	model := input.Models[feature]
	needsLLM := feature != hotkey.Transcribe || prefs.Features.Transcribe.Enhance
	var notes []string
	if model.ASR == "" {
		notes = append(notes, translator.T("Needs a speech model"))
	}
	if needsLLM && model.LLM == "" && feature != hotkey.Transcribe {
		notes = append(notes, translator.T("Needs an AI service"))
	}
	if len(notes) == 0 {
		uses := model.LLM
		if !needsLLM || uses == "" {
			uses = model.ASR
		}
		notes = []string{translator.T("Uses %s", uses), result}
	}
	state.Note = uitext.JoinSentences(translator, notes...)
	state.Steps = labSteps(translator, input, feature, changes)
	state.Changed = slices.ContainsFunc(changes, func(change labChangeViewState) bool { return change.Feature == feature })
	return state
}

// labRules is how many of the app rules apply to feature.
func labRules(prefs settings.Settings, groups []appctx.Group, feature string) int {
	return len(labGroups(prefs, groups, feature))
}

// buildLabChanges lists what differs from the defaults on Lab's pages.
func buildLabChanges(translator *i18n.Translator, prefs settings.Settings, models map[string]labModels) []labChangeViewState {
	var changes []labChangeViewState
	add := func(changed bool, feature, id, path, title, value string) {
		if !changed || prefs.Features.IsHidden(feature) {
			return
		}
		if value != "" {
			title = translator.T("%s: %s", title, value)
		}
		changes = append(changes, labChangeViewState{ID: feature + "." + id, Feature: feature, Path: path, Where: pageTitleFor(translator, "/"+feature), Text: title})
	}
	was, now := settings.Defaults(), prefs.Features
	onOff := func(on bool) string {
		if on {
			return translator.T("On")
		}
		return translator.T("Off")
	}
	for _, feature := range []string{hotkey.Transcribe, hotkey.Translate, hotkey.Rewrite} {
		own := featureOf(prefs, feature)
		add(own.ASR != "", feature, "asr", "/settings/"+feature, translator.T("Speech model"), models[feature].ASR)
		if feature == hotkey.Transcribe {
			add(now.EndWord != "", feature, "endword", "/lab-transcribe", translator.T("Say a word to stop"), now.EndWord)
		}
		add(own.LLM != "", feature, "llm", "/settings/"+feature, translator.T("AI service"), models[feature].LLM)
		if feature == hotkey.Transcribe {
			add(!now.Transcribe.Cleanup, feature, "cleanup", "/lab-transcribe", translator.T("Voxt’s clean-up rules"), onOff(false))
			add(now.Transcribe.CleanWhen() != was.Features.Transcribe.CleanWhen(), feature, "when", "/lab-transcribe", translator.T("When it polishes"), featureCleanWhen(translator, now.Transcribe.CleanWhen()).Value)
			add(now.Transcribe.Structure, feature, "structure", "/lab-transcribe", translator.T("Paragraphs and lists"), onOff(true))
		}
		add(own.Prompt != "", feature, "prompt", "/lab-"+feature, translator.T("Your own instructions"), "")
	}
	add(now.SessionsOn, hotkey.Rewrite, "sessions", labExperimentsPath, translator.T("Sessions"), onOff(true))
	meeting := now.Meeting
	add(meeting.ASR != "", settings.HideMeetings, "asr", "/settings/meetings", translator.T("Speech model"), models[settings.HideMeetings].ASR)
	add(meeting.LiveSpeakers, settings.HideMeetings, "livespeakers", "/settings/meetings", translator.T("Live speaker labels"), onOff(true))
	add(meeting.Speakers, settings.HideMeetings, "speakers", "/settings/meetings", translator.T("Speaker labels"), onOff(true))
	add(meeting.LLM != "", settings.HideMeetings, "llm", "/settings/meetings", translator.T("AI service"), models[settings.HideMeetings].LLM)
	add(strings.TrimSpace(meeting.CorrectionStyle) != "", settings.HideMeetings, "style", "/lab-meetings", translator.T("Your own instructions"), "")
	add(strings.TrimSpace(meeting.Prompt) != "", settings.HideMeetings, "template", "/lab-meetings", translator.T("Your own summary template"), "")
	add(meeting.PowerSaving, settings.HideMeetings, "powersaving", "/settings/meetings", translator.T("Use less power"), onOff(true))
	add(!prefs.Dictionary.ASRHints, hotkey.Transcribe, "hints", "/lab-transcribe", translator.T("Use your dictionary as hints"), onOff(false))
	add(prefs.Dictionary.NotesOff, hotkey.Transcribe, "notes", "/lab-transcribe", translator.T("Personal dictionary"), onOff(false))
	add(!prefs.AppEnhancement.Enabled, hotkey.Transcribe, "apprules", "/lab-transcribe", translator.T("App rules"), onOff(false))
	add(!prefs.Dictionary.Glossary, hotkey.Transcribe, "glossary", "/lab-transcribe", translator.T("Dictionary in the instructions"), onOff(false))
	return append(changes, fileOnlyChanges(translator, prefs)...)
}

// buildFeatureCustomised is what Lab changed about Transcribe's polish: its
// settings, its rules, and the app rules for it.
func buildFeatureCustomised(translator *i18n.Translator, prefs settings.Settings, groups []appctx.Group, builtin string) []featureCustomisedViewState {
	var items []featureCustomisedViewState
	for _, change := range buildLabChanges(translator, prefs, nil) {
		switch change.ID {
		case "transcribe.cleanup", "transcribe.when", "transcribe.structure":
			items = append(items, featureCustomisedViewState{Text: change.Text})
		case "transcribe.prompt":
			what := translator.T("edited")
			for _, line := range strings.Split(prefs.Features.Transcribe.Prompt, "\n") {
				if line = strings.TrimSpace(line); line != "" && !strings.Contains(builtin, line) {
					what = translator.T("added “%s”", firstWords(line, 60))
					break
				}
			}
			items = append(items, featureCustomisedViewState{Layer: layerRules, Text: translator.T("%s: %s", translator.T("Rules for %s", pageTitleFor(translator, "/"+hotkey.Transcribe)), what)})
		}
	}
	for _, group := range labGroups(prefs, groups, hotkey.Transcribe) {
		if strings.TrimSpace(group.Prompt) != "" {
			items = append(items, featureCustomisedViewState{Layer: layerApp, Text: translator.T("%s: %s", translator.T("App rule “%s”", group.Name), firstWords(group.Prompt, 60))})
		}
	}
	return items
}

// revertLabChange puts a change's setting back to the default.
func revertLabChange(s *settings.Settings, id string) {
	if path, ok := strings.CutPrefix(id, fileOnlyPrefix); ok {
		resetFileOnly(s, path)
		return
	}
	feature, name, _ := strings.Cut(id, ".")
	was := settings.Defaults()
	own := &s.Features.Meeting.Feature
	if feature != settings.HideMeetings {
		own = featurePart(s, feature)
	}
	switch name {
	case "asr":
		own.ASR = ""
	case "llm":
		own.LLM = ""
	case "prompt":
		own.Prompt = ""
	case "endword":
		s.Features.EndWord = ""
	case "when":
		s.Features.Transcribe.SetCleanWhen(was.Features.Transcribe.CleanWhen())
	case "cleanup":
		s.Features.Transcribe.Cleanup = was.Features.Transcribe.Cleanup
	case "structure":
		s.Features.Transcribe.Structure = false
	case "livespeakers":
		s.Features.Meeting.LiveSpeakers = false
	case "speakers":
		s.Features.Meeting.Speakers = false
	case "style":
		s.Features.Meeting.CorrectionStyle = ""
	case "template":
		s.Features.Meeting.Prompt = ""
	case "notes":
		s.Dictionary.NotesOff = false
	case "apprules":
		s.AppEnhancement.Enabled = true
	case "glossary":
		s.Dictionary.Glossary = true
	case "hints":
		s.Dictionary.ASRHints = true
	}
}

// firstWords is text's first line, cut to at most n characters.
func firstWords(text string, n int) string {
	text, _, _ = strings.Cut(strings.TrimSpace(text), "\n")
	if utf8.RuneCountInString(text) > n {
		return string([]rune(text)[:n-1]) + "…"
	}
	return text
}

type featureDemoText struct {
	From string `json:"from"`
	To   string `json:"to"`
}

// demoSentence is the Translate preview's sentence, by language; the rest show it in English.
var demoSentence = map[string]string{
	"en": "The demo has moved, so let’s pick it up next week", "zh-Hans": "演示改期了，我们下周再说", "zh-Hant": "示範改期了，我們下週再說",
	"ja": "デモは延期になったので、来週また話しましょう", "ko": "데모가 연기됐으니 다음 주에 다시 얘기해요", "es": "La demo se ha aplazado, lo vemos la semana que viene",
	"fr": "La démo est reportée, on en reparle la semaine prochaine", "de": "Die Demo ist verschoben, wir sprechen nächste Woche weiter",
}

// buildFeatureDemo is the example a feature's Preview shows with these settings.
func buildFeatureDemo(translator *i18n.Translator, feature, target string, polish bool) featureDemoText {
	switch feature {
	case hotkey.Translate:
		if demoSentence[target] == "" {
			target = "en"
		}
		from := translator.Locale()
		if demoSentence[from] == "" {
			from = "en"
		}
		if from == target {
			from = "zh-Hans"
			if target == from {
				from = "en"
			}
		}
		return featureDemoText{From: demoSentence[from], To: demoSentence[target]}
	case hotkey.Rewrite:
		return featureDemoText{
			From: translator.T("“thx will do, sorry for the delay!!” + more formal"),
			To:   translator.T("Thank you. I’ll take care of it, and apologies for the delay."),
		}
	}
	demo := featureDemoText{From: translator.T("um so Tuesday’s design review is moved to Thursday at 3 pm"), To: translator.T("Tuesday’s design review is moved to Thursday at 3 pm.")}
	if !polish {
		demo.To = demo.From
	}
	return demo
}
