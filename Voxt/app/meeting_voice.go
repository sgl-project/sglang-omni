package main

import (
	"path/filepath"
	"runtime"

	"github.com/egoist/mygo"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/meeting"
)

func voiceConsent(parent *mygo.Window) mygo.MessageOptions {
	return mygo.MessageOptions{
		Parent: parent, Type: mygo.MessageWarning,
		Message:       i18n.T("Allow voiceprint matching until you quit Voxt?"),
		Detail:        i18n.T("For each eligible MOSS final pass, including re-transcription, Voxt compares remote voices on this device. Voiceprints may be regulated biometric data. Check local law and obtain any required consent before each meeting. Voxt does not upload or save voiceprints or compare people across meetings. Speaker numbers are saved with the transcript and may be wrong. Turning this off does not undo saved labels.") + "\n\n" + i18n.T("Independent segments only apply when the meeting language is Chinese. Other languages and automatic detection use the standard mode. Each segment is transcribed once without the preceding transcript, so wording may change."),
		CheckboxLabel: i18n.T("I have permission to process these voices."),
		Buttons:       []string{i18n.T("Cancel"), i18n.T("Choose local model…"), i18n.T("Independent segments…")},
		DefaultButton: 0, CancelButton: 0,
	}
}

func voicePermission(result mygo.MessageResult, err error) bool {
	return err == nil && result.Button == 1 && result.CheckboxChecked
}

// The extra choice belongs only to initial setup. Confirmation dialogs
// for editing an existing transcript still accept only button 1.
func voiceSetupChoice(result mygo.MessageResult, err error) (allowed, independent bool) {
	if result.Button == 2 && result.CheckboxChecked && err == nil {
		return true, true
	}
	return voicePermission(result, err), false
}

// Consent is deliberately absent from persisted and imported preferences.
func (a *app) setVoiceMatching(enabled bool) {
	a.voiceSetup++
	if !enabled {
		if previous := a.voiceModel.Swap(nil); previous != nil {
			previous.Revoke()
		}
		return
	}
	if a.voiceModel.Load() != nil {
		return
	}
	if !a.meetingMTDReady() || a.prefs.Features.Meeting.NoFinalPass {
		a.toast(i18n.T("Enable the MOSS final pass and speaker labels for Chinese or English first."))
		return
	}
	generation, parent := a.voiceSetup, a.win
	consent := voiceConsent(parent)
	picker := mygo.OpenDialogOptions{
		Parent: parent, Title: i18n.T("Choose the 3D-Speaker CAM++ model"),
		Message:     "3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx",
		ButtonLabel: i18n.T("Enable voiceprint matching"),
		Filters:     []mygo.FileFilter{{Name: "ONNX", Extensions: []string{"onnx"}}},
	}
	a.async(func() {
		allowed, independent := voiceSetupChoice(mygo.Dialog.Message(consent))
		if !allowed {
			return
		}
		files, err := mygo.Dialog.Open(picker)
		if err == nil && len(files) == 0 {
			return
		}
		var model *meeting.VoiceModel
		if err == nil && len(files) == 1 {
			if bin, locateErr := omniLocate(); locateErr == nil {
				name := "meeting_voice_encoder"
				if runtime.GOOS == "windows" {
					name += ".exe"
				}
				model, err = meeting.OpenVoiceModel(filepath.Join(filepath.Dir(bin), name), files[0], independent)
			}
		}
		a.post(func() {
			if generation != a.voiceSetup || !a.meetingMTDReady() || a.prefs.Features.Meeting.NoFinalPass {
				if model != nil {
					model.Revoke()
				}
				return
			}
			if model == nil || err != nil {
				a.toast(i18n.T("Could not verify the local CAM++ model or encoder. Voiceprint matching is off."))
				return
			}
			a.voiceModel.Store(model)
		})
	})
}
