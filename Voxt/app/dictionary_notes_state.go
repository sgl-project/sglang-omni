package main

import (
	"strings"

	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

type dictionaryNotesViewState struct {
	Enabled  bool `json:"enabled"`
	NotesOff bool `json:"notes_off"`
	InUse    bool `json:"in_use"` // it has text, and requests carry it
}

func buildDictionaryNotesViewState(preferences settings.Settings) dictionaryNotesViewState {
	return dictionaryNotesViewState{Enabled: preferences.Dictionary.Enabled, NotesOff: preferences.Dictionary.NotesOff,
		InUse: strings.TrimSpace(session.PromptDictionary(preferences)) != ""}
}
