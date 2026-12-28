package main

import (
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/hotkey"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
	"github.com/sgl-project/sglang-omni/Voxt/internal/uitext"
)

type notesRowViewState struct {
	Meta       string `json:"meta"`
	ID         string `json:"id"`
	Text       string `json:"text"`
	TimeText   string `json:"time_text"`
	AppName    string `json:"app_name"` // the app the note was recorded in, if known
	CopyText   string `json:"copy_text"`
	EditText   string `json:"edit_text"`
	DeleteText string `json:"delete_text"`
}

// notesEditViewState is the note being edited in place: none when ID is "".
type notesEditViewState struct {
	ID     string `json:"id"`
	Draft  string `json:"draft"`
	Saving bool   `json:"saving"`
}

type notesShortcutViewState struct {
	PageHint     string   `json:"page_hint"` // under the page's title: how to record a note
	Keys         string   `json:"keys"`
	Problems     []string `json:"problems"`
	ProblemCodes []string `json:"problem_codes"`
	SystemCodes  []string `json:"system_codes"`
	EmptyHint    string   `json:"empty_hint"`
}

type notesViewState struct {
	Read        bool                      `json:"read"`
	Loading     bool                      `json:"loading"`
	Error       string                    `json:"error"`
	CountLabel  string                    `json:"count_label"`
	ReadingFont string                    `json:"reading_font,omitempty"`
	Rows        []notesRowViewState       `json:"rows"`
	Edit        notesEditViewState        `json:"edit"`
	Shortcut    notesShortcutViewState    `json:"shortcut"`
	Shortcuts   featureShortcutsViewState `json:"shortcuts"`
	KeyNotice   *keyNoticeViewState       `json:"key_notice,omitempty"` // over the notes
	EmptyKey    *keyButtonViewState       `json:"empty_key,omitempty"`  // in the page without notes
}

type notesViewStateInput struct {
	Notes            []store.Note
	Read             bool
	Loading          bool
	Error            string
	Features         settings.Features
	HotkeysInstalled bool
	ReadingFont      string
	Now              time.Time
	Recording        keyRecording
	Edit             notesEditViewState
}

// noteMeta is where and when a note was said: "From Slack, 2 hours ago".
func noteMeta(translator *i18n.Translator, note store.Note, now time.Time) string {
	when := uitext.TimeAgoFor(translator, note.CreatedAt, now)
	if note.AppName == "" {
		return when
	}
	return translator.T("From %s, %s", note.AppName, when)
}

func buildNotesViewState(translator *i18n.Translator, input notesViewStateInput) notesViewState {
	state := notesViewState{Read: input.Read, Loading: input.Loading, Error: input.Error, ReadingFont: input.ReadingFont, Edit: input.Edit}
	if len(input.Notes) > 0 {
		state.CountLabel = translator.N(len(input.Notes), "%d note", "%d notes", len(input.Notes))
	}
	state.Rows = make([]notesRowViewState, 0, len(input.Notes))
	for _, note := range input.Notes {
		state.Rows = append(state.Rows, notesRowViewState{
			ID: note.ID, Text: note.Text, TimeText: uitext.TimeAgoFor(translator, note.CreatedAt, input.Now), AppName: note.AppName, Meta: noteMeta(translator, note, input.Now),
			CopyText: translator.T("Copy: %s", noteExcerpt(note.Text)), EditText: translator.T("Edit %s", noteExcerpt(note.Text)),
			DeleteText: translator.T("Delete %s", noteExcerpt(note.Text)),
		})
	}
	state.Shortcut = buildNotesShortcutViewState(translator, input)
	state.Shortcuts = buildFeatureShortcutsViewState(translator, featureShortcutStateInput{
		Feature: hotkey.Note, Features: input.Features, HotkeysInstalled: input.HotkeysInstalled, Recording: input.Recording,
	})
	state.KeyNotice = buildKeyNoticeViewState(translator, input.Recording, input.Features, hotkey.Note)
	switch keys := input.Features.Note.Keys; {
	case state.KeyNotice != nil:
		state.EmptyKey = &state.KeyNotice.Key
	case len(state.Shortcut.Problems) > 0:
		key := buildKeyButtonViewState(translator, input.Recording, hotkey.ID(hotkey.Note, 0), translator.T("Notes"), uitext.HotkeyTextFor(translator, keys))
		state.EmptyKey = &key
	}
	return state
}

func buildNotesShortcutViewState(translator *i18n.Translator, input notesViewStateInput) notesShortcutViewState {
	current := input.Features.Note.Keys
	state := notesShortcutViewState{Keys: current}
	state.PageHint = translator.T("Say a thought in any app, and Voxt keeps it here as a note")
	state.EmptyHint = translator.T("Pick a key to start one.")
	state.Problems = uitext.HotkeyProblemsFor(translator, input.Features, hotkey.Note)[0]
	for _, problem := range hotkey.Check(input.Features) {
		if problem.Feature == hotkey.Note || problem.Code == hotkey.ProblemConflict && problem.Other == hotkey.Note {
			state.ProblemCodes = append(state.ProblemCodes, problem.Code)
			if problem.System != "" {
				state.SystemCodes = append(state.SystemCodes, problem.System)
			}
		}
	}
	if current != "" && len(state.Problems) == 0 {
		state.PageHint = translator.T("Press %s in any app and say a thought. Voxt keeps it here as a note", uitext.HotkeyTextFor(translator, current))
		state.EmptyHint = translator.T("Press %s to start one.", uitext.HotkeyTextFor(translator, current))
	}
	return state
}

func noteExcerpt(text string) string {
	if characters := []rune(text); len(characters) > 40 {
		return string(characters[:40]) + "…"
	}
	return text
}
