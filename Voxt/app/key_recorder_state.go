package main

import (
	"github.com/sgl-project/sglang-omni/Voxt/internal/hotkey"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/uitext"
)

// keyButtonViewState is a key button: the shortcut it shows, or what it
// says while it records.
type keyButtonViewState struct {
	ID        string `json:"id"` // hotkey.ID, and after it what tells two buttons of one shortcut apart
	Label     string `json:"label"`
	Text      string `json:"text"`
	Listening bool   `json:"listening,omitempty"`
	Refused   bool   `json:"refused,omitempty"` // Text says why the last keys were not taken
	Window    bool   `json:"window,omitempty"`  // the window hears the keys, not the helper
	Press     int    `json:"press,omitempty"`   // counts the keys heard: each refusal shakes
	Still     bool   `json:"still,omitempty"`   // Reduce motion
	Landed    int    `json:"landed,omitempty"`  // the key was taken just now: counts them, 0 for no
}

// keyNoticeViewState is a feature's page without a key to start it.
type keyNoticeViewState struct {
	Text string             `json:"text"`
	Key  keyButtonViewState `json:"key"`
}

// keyRecording is the one recording of a shortcut (keyRecorderState).
type keyRecording struct {
	ID      string // the button's; "": none runs
	Refused string
	Window  bool
	Press   int
	Still   bool

	// landed is the button whose key was taken just now, "" for none;
	// landings counts them.
	landed   string
	landings int
}

func buildKeyButtonViewState(translator *i18n.Translator, recording keyRecording, id, label, text string) keyButtonViewState {
	state := keyButtonViewState{ID: id, Label: label, Text: text}
	if recording.landed == id {
		state.Landed, state.Still = recording.landings, recording.Still
	}
	if recording.ID != id {
		return state
	}
	state.Listening, state.Text = true, translator.T("Type shortcut…")
	state.Window, state.Press, state.Still = recording.Window, recording.Press, recording.Still
	if recording.Refused != "" {
		state.Refused, state.Text = true, recording.Refused
	}
	return state
}

func buildKeyNoticeViewState(translator *i18n.Translator, recording keyRecording, features settings.Features, feature string) *keyNoticeViewState {
	if len(hotkey.HotkeysOf(features, feature)) > 0 {
		return nil
	}
	title := uitext.FeatureTitleFor(translator, feature)
	text := translator.T("%s has no key yet. Pick one to use it from any app.", title)
	switch feature {
	case hotkey.Note:
		text = translator.T("Notes has no key yet. Pick one to save a note from any app.")
	case hotkey.Task:
		text = translator.T("Tasks has no key yet. Pick one to speak a task from any app.")
	}
	return &keyNoticeViewState{Text: text, Key: buildKeyButtonViewState(translator, recording, hotkey.ID(feature, 0), title, translator.T("Choose a key"))}
}

func chordLabel(keys string) string { return uitext.HotkeyTextFor(i18n.CurrentTranslator(), keys) }
