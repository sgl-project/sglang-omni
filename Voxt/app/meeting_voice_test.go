package main

import (
	"errors"
	"testing"

	"github.com/egoist/mygo"
)

func TestVoiceMatchingRequiresConsent(t *testing.T) {
	var a app
	a.prefs.Features.Meeting.LiveSpeakers = true
	a.prefs.Features.Meeting.Speakers = true
	if a.voiceModel.Load() != nil || a.meetingSettingsModel().VoiceMatching {
		t.Fatal("other speaker options must not grant consent")
	}
	dialog := voiceConsent(nil)
	if dialog.DefaultButton != 0 || dialog.CancelButton != 0 || dialog.CheckboxChecked || dialog.CheckboxLabel == "" {
		t.Fatal("the default must be cancel with an unchecked permission box")
	}
	for _, result := range []mygo.MessageResult{{}, {Button: 1}, {CheckboxChecked: true}, {Button: -1, CheckboxChecked: true}} {
		if voicePermission(result, nil) {
			t.Errorf("unexpected permission from %+v", result)
		}
	}
	approved := mygo.MessageResult{Button: 1, CheckboxChecked: true}
	if !voicePermission(approved, nil) || voicePermission(approved, errors.New("dismissed")) {
		t.Fatal("only an explicit successful confirmation should open the model picker")
	}
}

func TestPersonalVoiceAndSummaryOptionsIndependent(t *testing.T) {
	a, _, _ := newTestApp(t)
	if a.personalVoiceFilter() != nil || a.meetingSettingsModel().ExcludeVoiceInputs {
		t.Fatal("must be opt-in")
	}
	dialog := personalConsent(nil)
	if dialog.DefaultButton != 0 || dialog.CancelButton != 0 || dialog.CheckboxChecked || dialog.CheckboxLabel == "" {
		t.Fatal("personal voice requires separate consent")
	}
	a.setExcludeVoiceInputs(true)
	if !a.settings.Get().Features.Meeting.ExcludeVoiceInputs || !a.meetingSettingsModel().ExcludeVoiceInputs || a.personalVoiceFilter() != nil || a.voiceModel.Load() != nil {
		t.Fatal("summary preference changed voice permissions")
	}
	a.setPersonalVoice(false)
	if !a.meetingSettingsModel().ExcludeVoiceInputs {
		t.Fatal("disabling voice filtering changed summaries")
	}
	a.setExcludeVoiceInputs(false)
	if a.settings.Get().Features.Meeting.ExcludeVoiceInputs {
		t.Fatal("summary preference did not reset")
	}
}
