package main

// The texts Lab edits, all in one sheet (lab_sheet.go): a feature's rules, a
// meeting's two, the user's own instructions, About the speech, and an app
// rule's instruction.

import (
	"strings"

	"github.com/sgl-project/sglang-omni/Voxt/internal/appctx"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

// The texts, by id; labCorrection and labSummary are two more.
const (
	labNotes       = "notes"
	labAbout       = "about"
	labRulesPrefix = "rules."
	labAppPrefix   = "app."
)

// labSheetViewState is the text the sheet edits.
type labSheetViewState struct {
	ID          string `json:"id"`
	Title       string `json:"title"`
	Sub         string `json:"sub"`
	Placeholder string `json:"placeholder,omitempty"`
	Text        string `json:"text"`
	// CanRestore: it is rules the user edited, and Voxt has its own.
	CanRestore bool `json:"can_restore,omitempty"`
}

// labOwnText is the user's own text of id, "" for none.
func (a *app) labOwnText(id string) string {
	prefs := a.prefs
	switch id {
	case labNotes:
		return prefs.Dictionary.Notes
	case labAbout:
		return prefs.Dictionary.SpeechContext
	case labCorrection:
		return prefs.Features.Meeting.CorrectionStyle
	case labSummary:
		return prefs.Features.Meeting.Prompt
	}
	if group, ok := strings.CutPrefix(id, labAppPrefix); ok {
		rule, _ := a.aeRules.Group(group)
		return rule.Prompt
	}
	return promptOf(prefs, strings.TrimPrefix(id, labRulesPrefix))
}

func (a *app) setLabText(id, text string) {
	if group, ok := strings.CutPrefix(id, labAppPrefix); ok {
		a.updateGroup(group, func(rule *appctx.Group) { rule.Prompt = text })
		return
	}
	a.updateSettings(func(s *settings.Settings) {
		switch id {
		case labNotes:
			s.Dictionary.Notes = text
		case labAbout:
			s.Dictionary.SpeechContext = text
		case labCorrection:
			s.Features.Meeting.CorrectionStyle = text
		case labSummary:
			s.Features.Meeting.Prompt = text
		default:
			featurePart(s, strings.TrimPrefix(id, labRulesPrefix)).Prompt = text
		}
	})
}

// labBuiltin is Voxt's own text of id, for the rules that have one.
func (a *app) labBuiltin(id string) string {
	switch {
	case labMeetingTest(id):
		_, builtin := labMeetingRules(a.prefs, id)
		return builtin
	case strings.HasPrefix(id, labRulesPrefix):
		return a.promptBuiltin(strings.TrimPrefix(id, labRulesPrefix))
	}
	return ""
}

func (a *app) saveLabText(id, text string) {
	text = strings.TrimSpace(text)
	if text == strings.TrimSpace(a.labBuiltin(id)) {
		text = "" // Voxt's own words are no words of the user's
	}
	was, off := a.labOwnText(id), a.prefs.Dictionary.NotesOff
	a.setLabText(id, text)
	if id == labNotes && off {
		a.updateSettings(func(s *settings.Settings) { s.Dictionary.NotesOff = false })
	}
	a.toastUndo(i18n.T("Saved"), func() {
		a.setLabText(id, was)
		if id == labNotes && off {
			a.updateSettings(func(s *settings.Settings) { s.Dictionary.NotesOff = true })
		}
	})
}

func (a *app) restoreLabText(id string) {
	was := a.labOwnText(id)
	a.setLabText(id, "")
	a.toastUndo(i18n.T("Restored Voxt’s version"), func() { a.setLabText(id, was) })
}

// labSheetModel is the text the sheet shows; nil while it is closed.
func (a *app) labSheetModel() *labSheetViewState {
	local := &a.lab.ui.sheet
	if !local.open {
		return nil
	}
	id := local.id
	own, builtin := a.labOwnText(id), a.labBuiltin(id)
	state := &labSheetViewState{ID: id, Text: own, CanRestore: builtin != "" && strings.TrimSpace(own) != ""}
	if strings.TrimSpace(own) == "" {
		state.Text = builtin
	}
	rules := i18n.T("Your version is used instead of Voxt’s. Words in braces, like USER_MAIN_LANGUAGE, are filled in for you")
	switch id {
	case labNotes:
		state.Title, state.Sub = i18n.T("Your instructions for every feature"), i18n.T("Sent after the rules of Transcribe, Translate, Ask and meetings")
		state.Placeholder = i18n.T("For example: “Kimi” is the product, “Moonshot” the company")
	case labAbout:
		state.Title, state.Sub = i18n.T("About the speech"), i18n.T("A few words about topics and names. Speech models get it as context for hearing you, online ones too. It is not a prompt for the language model, except that correcting a meeting reads it")
		state.Placeholder = i18n.T("For example: I work on LLM serving and speak Chinese with English technical terms.")
	case labCorrection:
		state.Title, state.Sub = i18n.T("Correction rules"), rules
	case labSummary:
		state.Title, state.Sub = i18n.T("Summary template"), rules
	default:
		if group, ok := strings.CutPrefix(id, labAppPrefix); ok {
			rule, _ := a.aeRules.Group(group)
			state.Title = i18n.T("Instruction for %s", rule.Name)
			state.Sub = i18n.T("Sent after your instructions, only in %s", appEnhancementGroupSummary(i18n.CurrentTranslator(), rule))
			state.Placeholder = appRulePlaceholder(i18n.CurrentTranslator())
			break
		}
		feature := strings.TrimPrefix(id, labRulesPrefix)
		state.Title, state.Sub = i18n.T("Rules for %s", pageTitle("/"+feature)), rules
	}
	return state
}

func appRulePlaceholder(translator *i18n.Translator) string {
	return translator.T("For example: this is a team chat; keep it short and casual, no greetings or sign-offs.")
}

// labLayerText is the text a layer of feature's instructions opens, "" for a
// layer that opens a page.
func labLayerText(feature, layer, rule string) string {
	switch layer {
	case layerRules:
		if labMeetingTest(feature) {
			return feature
		}
		return labRulesPrefix + feature
	case layerNotes:
		return labNotes
	case layerAbout:
		return labAbout
	case layerApp:
		if rule != "" {
			return labAppPrefix + rule
		}
	}
	return ""
}
