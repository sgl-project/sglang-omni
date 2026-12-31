package main

import (
	"runtime"

	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/permission"
)

// System Settings panes.
const (
	privacyMicrophone    = "x-apple.systempreferences:com.apple.preference.security?Privacy_Microphone"
	privacyAccessibility = "x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility"
	privacyListenEvent   = "x-apple.systempreferences:com.apple.preference.security?Privacy_ListenEvent"
	privacySpeech        = "x-apple.systempreferences:com.apple.preference.security?Privacy_SpeechRecognition"
	privacyScreenCapture = "x-apple.systempreferences:com.apple.preference.security?Privacy_ScreenCapture"
	privacyAudioCapture  = "x-apple.systempreferences:com.apple.preference.security?Privacy_AudioCapture"
)

// systemSettingsURL is the page of the current OS's settings for a macOS pane.
func systemSettingsURL(pane string) string { return systemSettingsURLOn(runtime.GOOS, pane) }

func systemSettingsURLOn(goos, pane string) string {
	if goos != "windows" {
		return pane
	}
	switch pane {
	case privacyMicrophone:
		return "ms-settings:privacy-microphone"
	case privacySpeech:
		return "ms-settings:privacy-speech"
	case privacyAudioCapture, soundInputURL:
		return "ms-settings:sound"
	case storageSettingsURL:
		return "ms-settings:storagesense"
	}
	return "ms-settings:privacy"
}

type permissionRowViewState struct {
	PermissionID string `json:"permission_id"`
	SettingsURL  string `json:"settings_url"`
	Status       string `json:"status"`
	Allowed      bool   `json:"allowed"`
	Known        bool   `json:"known"`
	Tip          string `json:"tip,omitempty"` // the status's tooltip when not Known
	Ask          bool   `json:"ask"`
	Open         bool   `json:"open"`
	// Checking: System Audio Recording's self-test runs, so a spinner is the status's icon.
	Checking bool `json:"checking,omitempty"`
}

type permissionsViewState struct {
	AskRequired       bool                   `json:"ask_required"`
	Microphone        permissionRowViewState `json:"microphone"`
	Accessibility     permissionRowViewState `json:"accessibility"`
	SystemAudio       permissionRowViewState `json:"system_audio"`
	SpeechRecognition permissionRowViewState `json:"speech_recognition"`
	// SpeechHidden: this computer has no System dictation (the helper does
	// not answer speech.recognize), so the row would ask for nothing.
	SpeechHidden bool `json:"speech_hidden,omitempty"`
	// ScreenRecording is nil where Voxt cannot take a window's picture.
	ScreenRecording *permissionRowViewState `json:"screen_recording,omitempty"`
}

type permissionsStateInput struct {
	Microphone        permission.State
	Accessibility     bool
	SpeechRecognition permission.State
	NoDictation       bool   // the ready helper has no speech.recognize (Windows)
	SystemAudio       string // settings.Setup.SystemAudio
	CanRecordScreen   bool   // the helper takes a window's picture
	ScreenRecording   bool
	Checking          bool // System Audio Recording's self-test runs
}

func buildPermissionsViewState(translator *i18n.Translator, input permissionsStateInput) permissionsViewState {
	microphoneText, microphoneAllowed := permissionStatusText(translator, input.Microphone)
	accessibilityText := translator.T("Not allowed")
	if input.Accessibility {
		accessibilityText = translator.T("Allowed")
	}
	speechText, speechAllowed := permissionStatusText(translator, input.SpeechRecognition)
	state := permissionsViewState{
		AskRequired: input.Microphone == permission.NotDetermined || !input.Accessibility,
		Microphone: permissionRowViewState{
			PermissionID: proto.PermissionMicrophone, SettingsURL: privacyMicrophone,
			Status: microphoneText, Allowed: microphoneAllowed, Known: true,
			Open: !microphoneAllowed && input.Microphone != permission.NotDetermined, // else the notice above asks
		},
		Accessibility: permissionRowViewState{
			PermissionID: proto.PermissionAccessibility, SettingsURL: privacyAccessibility,
			Status: accessibilityText, Allowed: input.Accessibility, Known: true,
			Open: !input.Accessibility,
		},
		SystemAudio:  systemAudioPermission(translator, input.SystemAudio, input.Checking),
		SpeechHidden: input.NoDictation,
		SpeechRecognition: permissionRowViewState{
			PermissionID: proto.PermissionSpeechRecognition, SettingsURL: privacySpeech,
			Status: speechText, Allowed: speechAllowed, Known: true,
			Ask: input.SpeechRecognition == permission.NotDetermined, Open: !speechAllowed && input.SpeechRecognition != permission.NotDetermined,
		},
	}
	if input.CanRecordScreen {
		// macOS does not tell a permission never asked for from a denied one.
		row := permissionRowViewState{
			PermissionID: proto.PermissionScreenRecording, SettingsURL: privacyScreenCapture,
			Status: translator.T("Not allowed"), Allowed: input.ScreenRecording, Known: true,
			Ask: !input.ScreenRecording, // asks, and opens System Settings, as macOS asks only once
		}
		if input.ScreenRecording {
			row.Status = translator.T("Allowed")
		}
		state.ScreenRecording = &row
	}
	return state
}

// systemAudioPermission is the System Audio Recording row from what Voxt
// last found (settings.Setup.SystemAudio). No call reads this permission:
// Ask and Check again run the helper's self-test. When the test could not
// tell, the row says Voxt asked and leaves System Settings as the way.
// checking: the test runs now, and the row keeps what it said until then.
func systemAudioPermission(translator *i18n.Translator, found string, checking bool) permissionRowViewState {
	return systemAudioPermissionOn(runtime.GOOS, translator, found, checking)
}

func systemAudioPermissionOn(platform string, translator *i18n.Translator, found string, checking bool) permissionRowViewState {
	row := permissionRowViewState{PermissionID: proto.PermissionSystemAudio, SettingsURL: privacyAudioCapture, Known: true, Checking: checking}
	if platform == "windows" { // WASAPI loopback does not require a macOS privacy prompt.
		row.SettingsURL = ""
		row.Checking = false
		found = proto.PermGranted
	}
	switch found {
	case "":
		row.Status, row.Ask = translator.T("Not asked yet"), true
	case proto.PermGranted:
		row.Status, row.Allowed = translator.T("Allowed"), true
	case proto.PermDenied:
		row.Status, row.Open = translator.T("Not allowed"), true
	default:
		row.Status, row.Known, row.Open = translator.T("Asked: check System Settings"), false, true
		row.Tip = translator.T("If you allowed it when macOS asked, it is on. No prompt means macOS asked before. Check it in System Settings.")
	}
	return row
}

func permissionStatusText(translator *i18n.Translator, state permission.State) (string, bool) {
	switch state {
	case permission.Granted:
		return translator.T("Allowed"), true
	case permission.Denied:
		return translator.T("Not allowed"), false
	case permission.Restricted:
		return translator.T("Restricted by your organisation"), false
	case permission.NotDetermined:
		return translator.T("Not asked yet"), false
	default:
		return translator.T("Unknown"), false
	}
}
