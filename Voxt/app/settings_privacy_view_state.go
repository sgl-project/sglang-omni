package main

import (
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

type settingsPrivacyViewState struct {
	SendWindow                 bool `json:"send_window"`
	SendClipboard              bool `json:"send_clipboard"`
	SendClipboardWithSelection bool `json:"send_clipboard_with_selection"`
	KeepHistory                bool `json:"keep_history"`
	// SessionsOn: Experimental's Sessions switch is on, which Keep a history
	// then says it covers.
	SessionsOn       bool                     `json:"sessions_on,omitempty"`
	KeepAudio        bool                     `json:"keep_audio"`
	KeepAudioEnabled bool                     `json:"keep_audio_enabled"`
	KeepFor          string                   `json:"keep_for,omitempty"` // "3 months"
	KeepForOptions   []historyChoiceViewState `json:"keep_for_options,omitempty"`
	LogText          bool                     `json:"log_text"`
	ClearHistoryAsk  bool                     `json:"clear_history_ask"`
	HistoryAccess    historyAccessViewState   `json:"history_access"`
}

type settingsPrivacyStateInput struct {
	Privacy         settings.Privacy
	History         settings.History
	SessionsOn      bool
	ClearHistoryAsk bool
	HistoryAccess   historyAccessViewState
}

func buildSettingsPrivacyViewState(translator *i18n.Translator, input settingsPrivacyStateInput) settingsPrivacyViewState {
	options := historyKeepDayOptions(translator)
	keepFor := options[0].Label
	if !input.History.CleanupOff {
		for _, option := range options {
			if option.Value == input.History.Days() {
				keepFor = option.Label
			}
		}
	}
	return settingsPrivacyViewState{
		KeepFor: keepFor, KeepForOptions: options,
		SendWindow: input.Privacy.SendWindow, SendClipboard: input.Privacy.SendClipboardImage,
		SendClipboardWithSelection: input.Privacy.SendClipboardImageWithSelection,
		KeepHistory:                input.Privacy.KeepHistory, KeepAudio: input.Privacy.KeepAudio, KeepAudioEnabled: input.Privacy.KeepHistory,
		SessionsOn: input.SessionsOn,
		LogText:    input.Privacy.LogText, ClearHistoryAsk: input.ClearHistoryAsk, HistoryAccess: input.HistoryAccess,
	}
}
