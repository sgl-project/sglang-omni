package main

// The instructions a feature's Lab page shows as layers: what the AI service
// is sent, in the order compose and meeting build it.

import (
	"strings"

	"github.com/sgl-project/sglang-omni/Voxt/internal/appctx"
	"github.com/sgl-project/sglang-omni/Voxt/internal/compose"
	"github.com/sgl-project/sglang-omni/Voxt/internal/hotkey"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/meeting"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// The meetings' two sets of instructions, as Lab's test names them.
const (
	labCorrection = "meetings.correction"
	labSummary    = "meetings.summary"
)

// The layers, by id.
const (
	layerRules   = "rules"
	layerCleanup = "cleanup"
	layerAbout   = "about"
	layerNotes   = "notes"
	layerApp     = "app"
	layerWords   = "words"
	layerSaid    = "said"
)

type labLayerViewState struct {
	ID    string `json:"id"`
	Title string `json:"title"`
	// Value is whose words they are, or how much there is: "Voxt’s", "2 apps".
	Value string `json:"value"`
	Text  string `json:"text"` // all of it
	// Locked is Voxt's own, which cannot be edited; Fixed has nothing to open.
	Locked bool `json:"locked,omitempty"`
	Fixed  bool `json:"fixed,omitempty"`
	// Edits is the text it opens in the sheet, "" for one that opens a page.
	Edits string `json:"edits,omitempty"`
	// Skipped: the test leaves it out.
	Skipped bool `json:"skipped,omitempty"`
	// Unsent: it is off or empty, so requests go without it, and Text only
	// says what it is for.
	Unsent bool `json:"unsent,omitempty"`
}

type labLayersInput struct {
	Settings settings.Settings
	Feature  string // hotkey's, or labCorrection or labSummary
	Rules    string // the feature's own, or Voxt's
	Terms    []store.Term
	// Groups are the app rules for the feature, Group the test's.
	Groups []appctx.Group
	Group  *appctx.Group
	Said   string
	// Selected is the text Ask's test is about, sent before what was said.
	Selected string
	Skipped  map[string]bool
}

func buildLabLayers(translator *i18n.Translator, input labLayersInput) []labLayerViewState {
	prefs := input.Settings
	off := translator.T("Off") // a switch only the settings file has
	var layers []labLayerViewState
	add := func(layer labLayerViewState) {
		layer.Text = strings.TrimSpace(layer.Text)
		layer.Skipped = input.Skipped[layer.ID]
		rule := ""
		if input.Group != nil {
			rule = input.Group.ID
		}
		layer.Edits = labLayerText(input.Feature, layer.ID, rule)
		layers = append(layers, layer)
	}
	rules := labLayerViewState{ID: layerRules, Text: input.Rules, Value: translator.T("Voxt’s")}
	own := false
	switch input.Feature {
	case labCorrection:
		rules.Title, own = translator.T("Correction rules"), strings.TrimSpace(prefs.Features.Meeting.CorrectionStyle) != ""
	case labSummary:
		rules.Title, own = translator.T("Summary template"), strings.TrimSpace(prefs.Features.Meeting.Prompt) != ""
	default:
		rules.Title, own = translator.T("Rules for %s", pageTitleFor(translator, "/"+input.Feature)), promptOf(prefs, input.Feature) != ""
	}
	if own {
		rules.Value = translator.X("instructions", "Edited")
	}
	add(rules)

	words := labLayerViewState{ID: layerWords, Title: translator.T("Dictionary"), Text: translator.T("Names and words, spelled the way you want")}
	var names []string
	for _, term := range input.Terms {
		if term.Enabled {
			names = append(names, term.Term)
		}
	}
	words.Value = translator.N(len(names), "%d word", "%d words", len(names))
	if len(names) > 0 {
		words.Text = strings.Join(names, translator.T(", "))
	}
	if !prefs.Dictionary.Enabled || !prefs.Dictionary.Glossary {
		words.Value = off
	}
	words.Unsent = len(names) == 0 || words.Value == off
	words.Value = dictionaryInUse(translator, prefs, words.Value, len(names) > 0 && words.Value != off)
	notes := labLayerViewState{ID: layerNotes, Title: translator.T("Personal dictionary"), Value: translator.T("Every feature"), Text: prefs.Dictionary.Notes}
	if strings.TrimSpace(notes.Text) == "" {
		notes.Text = translator.T("Sent with every feature’s rules")
	} else if session.PromptDictionary(prefs) == "" {
		notes.Value = off
	}
	notes.Unsent = session.PromptDictionary(prefs) == ""
	said := labLayerViewState{ID: layerSaid, Title: translator.T("The user’s words"), Value: translator.T("Each time"), Text: strings.TrimSpace(input.Selected + "\n\n" + input.Said), Fixed: true}

	switch input.Feature {
	case labSummary:
		said.Title = translator.T("The transcript")
		add(said)
		return layers
	case labCorrection:
		about := labLayerViewState{ID: layerAbout, Title: translator.T("About the speech"), Value: translator.T("Every feature"), Text: prefs.Dictionary.SpeechContext}
		if strings.TrimSpace(about.Text) == "" {
			about.Text, about.Unsent = translator.T("A few words about topics and names"), true
		}
		add(about)
		add(words)
		add(notes)
		said.Title = translator.T("The transcript")
		add(said)
		return layers
	case hotkey.Transcribe:
		cleanup := labLayerViewState{ID: layerCleanup, Title: translator.T("Clean-up rules"), Value: translator.T("Voxt’s"), Locked: true, Fixed: true,
			Text: compose.CleanupRules(compose.Input{MainLanguage: session.MainLanguage(prefs, translator.Locale()), OtherLanguages: prefs.General.OtherLanguages})}
		if !prefs.Features.Transcribe.Cleanup {
			cleanup.Value, cleanup.Unsent = off, true
		}
		add(cleanup)
	}
	add(notes)
	if !prefs.Features.IsHidden(settings.HideAppEnhancement) {
		add(labAppLayer(translator, input))
	}
	add(words)
	add(said)
	return layers
}

// labAppLayer is the app rule: the one the test is in, or how many there are.
func labAppLayer(translator *i18n.Translator, input labLayersInput) labLayerViewState {
	layer := labLayerViewState{ID: layerApp, Title: translator.T("App rule"), Value: translator.T("None yet"), Text: translator.T("Write differently in the apps you choose"), Unsent: true}
	switch n := len(input.Groups); {
	case !input.Settings.AppEnhancement.Enabled:
		layer.Value = translator.T("Off")
	case input.Group != nil:
		layer.Value, layer.Text, layer.Unsent = input.Group.Name, input.Group.Prompt, false
	case n > 0:
		layer.Value = translator.N(n, "%d app", "%d apps", n)
		layer.Text = translator.T("Only in the apps that have a rule for %s. Choose one under Test to see it", pageTitleFor(translator, "/"+input.Feature))
	}
	return layer
}

// labGroups are the app rules that apply to feature.
func labGroups(prefs settings.Settings, groups []appctx.Group, feature string) []appctx.Group {
	if !prefs.AppEnhancement.Enabled || prefs.Features.IsHidden(settings.HideAppEnhancement) {
		return nil
	}
	var out []appctx.Group
	for _, group := range groups {
		on := false
		switch feature {
		case hotkey.Transcribe:
			on = group.Features.Transcribe
		case hotkey.Translate:
			on = group.Features.Translate
		case hotkey.Rewrite:
			on = group.Features.Rewrite
		}
		if on && group.Enabled {
			out = append(out, group)
		}
	}
	return out
}

// labMeetingRules are the instructions a meeting's correction or summary
// uses now: the user's, or Voxt's.
func labMeetingRules(prefs settings.Settings, id string) (rules, builtin string) {
	rules, builtin = prefs.Features.Meeting.CorrectionStyle, meeting.DefaultCorrectionStyle
	if id == labSummary {
		rules, builtin = prefs.Features.Meeting.Prompt, meeting.DefaultSummaryPrompt
	}
	if strings.TrimSpace(rules) == "" {
		rules = builtin
	}
	return rules, builtin
}
