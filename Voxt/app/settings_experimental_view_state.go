package main

import (
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

type settingsExperimentalViewState struct {
	SessionsOn bool `json:"sessions_on,omitempty"`
	// SGLive: tasks go to an SGLive gateway; nil without one.
	SGLive *sgliveSettingsViewState `json:"sglive,omitempty"`
	// SessionsUnsaved: sessions are on with Privacy's history off, so
	// they end when Voxt quits.
	SessionsUnsaved       bool `json:"sessions_unsaved,omitempty"`
	MeetingVoiceAvailable bool `json:"meeting_voice_available,omitempty"`
	MeetingVoice          bool `json:"meeting_voice,omitempty"`
}

func buildSettingsExperimentalViewState(features settings.Features, keepHistory bool) settingsExperimentalViewState {
	return settingsExperimentalViewState{SessionsOn: features.SessionsOn, SessionsUnsaved: features.SessionsOn && !keepHistory}
}

type sgliveSettingsViewState struct {
	ScreenRecording permissionRowViewState `json:"screen_recording"`
	Accessibility   permissionRowViewState `json:"accessibility"`
}

// buildSGLiveSettingsViewState leaves both permissions unknown. The gateway
// needs them and does not report them, and Voxt's own say nothing about it.
func buildSGLiveSettingsViewState(translator *i18n.Translator) *sgliveSettingsViewState {
	row := permissionRowViewState{Status: translator.T("Check in System Settings"), Tip: translator.T("Voxt cannot read the permissions of another app"), Open: true}
	state := &sgliveSettingsViewState{ScreenRecording: row, Accessibility: row}
	state.ScreenRecording.SettingsURL = privacyScreenCapture
	state.Accessibility.SettingsURL = privacyAccessibility
	return state
}
