package main

import (
	"slices"
	"strings"

	"github.com/sgl-project/sglang-omni/Voxt/internal/compose"
	"github.com/sgl-project/sglang-omni/Voxt/internal/hotkey"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

type featureCardViewState struct {
	Show bool `json:"show"`
	Size int  `json:"size"`
}

type featurePromptViewState struct {
	Target        *featureSelectViewState `json:"target,omitempty"`
	TargetWarning bool                    `json:"target_warning"`
	// Languages lists the user's languages while the target is Automatic,
	// which goes between them.
	Languages string               `json:"languages,omitempty"`
	Cleanup   bool                 `json:"cleanup"`
	Polish    bool                 `json:"polish_instruction,omitempty"`
	Card      featureCardViewState `json:"card"`
}

type featurePromptStateInput struct {
	Feature  string
	Settings settings.Settings
}

func buildFeaturePromptViewState(translator *i18n.Translator, input featurePromptStateInput) featurePromptViewState {
	feature := input.Feature
	state := featurePromptViewState{Card: featureCardViewState{Size: input.Settings.Features.CardSize(feature)}}
	switch feature {
	case hotkey.Translate:
		state.Card.Show = input.Settings.Features.Translate.ShowCard
		state.Cleanup = input.Settings.Features.Translate.Cleanup
		target := featureTranslateTargetSelect(translator, input.Settings)
		state.Target = &target
		if input.Settings.Features.Translate.Target == "" {
			state.Languages = featureLanguages(translator, input.Settings)
		}
		own := promptOf(input.Settings, feature)
		state.TargetWarning = own != "" && !strings.Contains(own, targetVar)
	case hotkey.Rewrite:
		state.Card.Show = input.Settings.Features.Rewrite.ShowCard
		state.Cleanup = input.Settings.Features.Rewrite.Cleanup
		state.Polish = input.Settings.Features.Rewrite.PolishInstruction
	default:
		state.Card.Show = input.Settings.Features.Transcribe.ShowCard
	}
	return state
}

func featureLanguages(translator *i18n.Translator, prefs settings.Settings) string {
	main := session.MainLanguage(prefs, translator.Locale())
	names := []string{compose.LanguageName(main, translator.Locale())}
	for _, code := range withoutLanguage(prefs.General.OtherLanguages, main) {
		names = append(names, compose.LanguageName(code, translator.Locale()))
	}
	return strings.Join(names, translator.T(", "))
}

func featureTranslateTargetSelect(translator *i18n.Translator, settingsValue settings.Settings) featureSelectViewState {
	automatic := translator.T("Automatic (now: %s)", compose.LanguageName(session.TranslateTarget(settings.Settings{General: settingsValue.General}, translator.Locale(), ""), translator.Locale()))
	state := featureSelectViewState{Value: automatic}
	state.Options = append(state.Options, featureOptionViewState{Label: automatic})
	for _, code := range compose.TargetLanguages {
		state.Options = append(state.Options, featureOptionViewState{Label: compose.LanguageName(code, translator.Locale()), Value: code})
	}
	if index := slices.Index(compose.TargetLanguages, settingsValue.Features.Translate.Target); index >= 0 {
		state.Value = state.Options[index+1].Label
	} else if target := settingsValue.Features.Translate.Target; target != "" {
		state.Value = compose.LanguageName(target, translator.Locale())
		state.Options = append(state.Options, featureOptionViewState{Label: state.Value, Value: target})
	}
	return state
}

func promptBuiltinFor(settingsValue settings.Settings, feature string, translator *i18n.Translator) string {
	input := previewInputFor(settingsValue, feature, "", translator)
	// The clean-up rules are a layer of their own, sent after any rules.
	input.KeepVariables, input.Cleanup = true, false
	output, err := compose.Build(input)
	if err != nil {
		return ""
	}
	return output.System
}

// composedPreviewFor is the request a session would send with the
// settings and the rules as typed, for the sample text: the personal
// dictionary (session.PromptDictionary) and the glossary's enabled terms,
// as a session adds them (run_listen.go, write.go).
func composedPreviewFor(settingsValue settings.Settings, feature, prompt string, glossary []store.Term, translator *i18n.Translator) (compose.Output, error) {
	input := previewInputFor(settingsValue, feature, prompt, translator)
	input.Dictionary = session.PromptDictionary(settingsValue)
	input.Glossary = enabledTerms(settingsValue, glossary)
	// As savePrompt saves it: the built-in rules are no prompt of one's own,
	// whose layers (the dictionary among them) would come in another order.
	if strings.TrimSpace(input.TaskPrompt) == strings.TrimSpace(promptBuiltinFor(settingsValue, feature, translator)) {
		input.TaskPrompt = ""
	}
	return compose.Build(input)
}

// enabledDictionaryTerms are the entries the dictionary can use: both the
// dictionary and the entry itself are on. Hints and the language-model
// glossary then apply their own switches to this same list.
func enabledDictionaryTerms(prefs settings.Settings, terms []store.Term) []store.Term {
	if !prefs.Dictionary.Enabled {
		return nil
	}
	var out []store.Term
	for _, term := range terms {
		if term.Enabled {
			out = append(out, term)
		}
	}
	return out
}

func dictionaryWordCount(prefs settings.Settings, terms []store.Term) int {
	return len(enabledDictionaryTerms(prefs, terms))
}

// enabledTerms are the dictionary's words a language-model request carries.
func enabledTerms(prefs settings.Settings, terms []store.Term) []compose.Term {
	if !prefs.Dictionary.Glossary {
		return nil
	}
	var out []compose.Term
	for _, term := range enabledDictionaryTerms(prefs, terms) {
		out = append(out, compose.Term{Term: term.Term, Aliases: term.Aliases})
	}
	return out
}

// wholePrompt is output's messages, in order, as one text.
func wholePrompt(output compose.Output) string {
	var parts []string
	for _, message := range output.Messages() {
		parts = append(parts, message.Content)
	}
	return strings.Join(parts, "\n\n")
}

func previewInputFor(settingsValue settings.Settings, feature, prompt string, translator *i18n.Translator) compose.Input {
	general := settingsValue.General
	input := compose.Input{
		TaskPrompt: prompt, MainLanguage: session.MainLanguage(settingsValue, translator.Locale()), OtherLanguages: general.OtherLanguages,
	}
	switch feature {
	case hotkey.Translate:
		featureSettings := settingsValue.Features.Translate
		input.Task, input.Cleanup, input.Text = compose.Translate, featureSettings.Cleanup, trySampleFor(translator)
		input.TargetLanguage = session.TranslateTarget(settingsValue, translator.Locale(), "")
	case hotkey.Rewrite:
		input.Task, input.Cleanup = compose.Rewrite, settingsValue.Features.Rewrite.Cleanup
		input.Instruction, input.Text = rewriteSampleFor(translator)
	default:
		featureSettings := settingsValue.Features.Transcribe
		input.Task, input.Cleanup, input.Structure, input.Text = compose.Transcribe, featureSettings.Cleanup, featureSettings.Structure, trySampleFor(translator)
	}
	return input
}

func trySampleFor(translator *i18n.Translator) string {
	return translator.T("um so the meeting moves to Thursday at three, no, at four")
}

func rewriteSampleFor(translator *i18n.Translator) (instruction, selection string) {
	return translator.T("um make it shorter, no, more formal"), translator.T("hey, the release slips to thursday because the tests are still running, sorry!")
}
