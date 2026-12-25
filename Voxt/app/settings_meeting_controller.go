package main

import (
	"context"
	"slices"
	"strings"

	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/local"
	"github.com/sgl-project/sglang-omni/Voxt/internal/meeting"
	"github.com/sgl-project/sglang-omni/Voxt/internal/models"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

func (a *app) meetingSettingsKey() string {
	meeting := a.prefs.Features.Meeting
	return meeting.Mode + "|" + b2s(meeting.HideFromSharing) + "|" + b2s(meeting.NoDetect) + "|" + b2s(meeting.AutoStart)
}

func (a *app) meetingSettingsSync() {
	if a.meetingUI == nil {
		a.meetingUI = &meetingSettingsUI{correction: speechContextState{text: meeting.DefaultCorrectionStyle}}
	}
	local := a.meetingUI
	savedStyle := a.prefs.Features.Meeting.CorrectionStyle
	if !local.correction.dirty && savedStyle != local.correction.seen {
		local.correction.text, local.correction.seen = savedStyle, savedStyle
		if savedStyle == "" {
			local.correction.text = meeting.DefaultCorrectionStyle
		}
	}
	seen := a.meetingSettingsKey()
	if local.seen == seen {
		return
	}
	local.seen = seen
	local.mode = a.prefs.Features.Meeting.Mode
	local.hide = a.prefs.Features.Meeting.HideFromSharing
	local.detect = !a.prefs.Features.Meeting.NoDetect
	local.auto = a.prefs.Features.Meeting.AutoStart
}

func (a *app) meetingSettingsModel() settingsMeetingViewState {
	a.meetingSettingsSync()
	meeting := a.prefs.Features.Meeting
	meeting.Mode = a.meetingUI.mode
	meeting.HideFromSharing = a.meetingUI.hide
	meeting.NoDetect = !a.meetingUI.detect
	meeting.AutoStart = a.meetingUI.auto
	readyASR := a.installed(local.ASR)
	shownASR := slices.DeleteFunc(slices.Clone(readyASR), func(model local.Model) bool { return a.modelHidden(model.ID) })
	automaticASR, _ := local.Choose(a.meetingAutomaticASR(readyASR), "")
	speakerStatus := a.modelStatus[models.SpeakerDiarization]
	percent := 0
	if speakerStatus.Total > 0 {
		percent = int(min(speakerStatus.Done*100/speakerStatus.Total, 100))
	}
	return buildSettingsMeetingViewState(i18n.CurrentTranslator(), settingsMeetingStateInput{
		VoiceMatching: a.voiceModel.Load() != nil,
		SpeakerReady:  speakerStatus.Installed, SpeakerOnDisk: speakerStatus.OnDisk, SpeakerDownloading: speakerStatus.Downloading, SpeakerProgress: percent, SpeakerFailed: speakerStatus.Err != nil,
		Meeting: meeting, ReadyASR: readyASR, ShownASR: shownASR, AutomaticASR: automaticASR, ReadyLLM: a.installed(local.LLM), CorrectionText: a.meetingUI.correction.text,
		AutomaticTranslate: session.TranslateTarget(a.prefs, i18n.Locale(), ""),
	})
}

func (a *app) setMeetingCaptureMode(captureMode string) {
	a.meetingSettingsSync()
	a.meetingUI.mode = captureMode
	a.updateSettings(func(current *settings.Settings) { current.Features.Meeting.Mode = captureMode })
}

func (a *app) setMeetingHideFromSharing(hideFromSharing bool) {
	a.meetingSettingsSync()
	a.meetingUI.hide = hideFromSharing
	a.updateSettings(func(current *settings.Settings) { current.Features.Meeting.HideFromSharing = hideFromSharing })
	a.applyMeetingOverlayProtection()
	a.syncMeetingAsk() // meeting_ask_window.go: the card follows it too
}

// setMeetingDetect turns the detection of meetings on or off; off, a
// question on screen goes too (meeting_detect.go).
func (a *app) setMeetingDetect(detect bool) {
	a.meetingSettingsSync()
	a.meetingUI.detect = detect
	a.updateSettings(func(current *settings.Settings) { current.Features.Meeting.NoDetect = !detect })
	if !detect {
		a.ask.snoozed = ""
		a.closeMeetingAsk()
	}
	a.syncMicWatch()
}

// setMeetingAutoStart chooses whether a detected meeting starts without
// asking.
func (a *app) setMeetingAutoStart(auto bool) {
	a.meetingSettingsSync()
	a.meetingUI.auto = auto
	a.updateSettings(func(current *settings.Settings) { current.Features.Meeting.AutoStart = auto })
	a.meetingDetectChanged() // meeting_detect.go: a card that asks is answered
}

func (a *app) setMeetingASR(speechModelID string) {
	a.updateSettings(func(current *settings.Settings) { current.Features.Meeting.ASR = speechModelID })
}

func (a *app) setMeetingLanguage(languageCode string) {
	a.updateSettings(func(current *settings.Settings) { current.Features.Meeting.Lang = languageCode })
	if a.meetMgr != nil && a.meetingActive() {
		a.meetMgr.SetSpeechLang(a.meetingLang()) // the meeting under way hears the new language too
	}
}

// setMeetingSpeakers turns speaker labels on or off. A meeting that
// is recording reads it again when it ends: turned on midway, its system
// track is recognised again after the end.
func (a *app) setMeetingSpeakers(on bool) {
	if !on {
		a.setVoiceMatching(false)
	}
	a.updateSettings(func(current *settings.Settings) { current.Features.Meeting.Speakers = on })
}

func (a *app) setMeetingLLM(languageModelID string) {
	a.updateSettings(func(current *settings.Settings) { current.Features.Meeting.LLM = languageModelID })
}

func (a *app) setMeetingPresentation(seconds int) {
	a.updateSettings(func(current *settings.Settings) { current.Features.Meeting.PresentationSeconds = seconds })
}

// setMeetingTranslateTarget sets the language live translation writes in
// ("" = Automatic); a meeting translating now switches to it.
func (a *app) setMeetingTranslateTarget(languageCode string) {
	a.saveMeetingTarget(languageCode)
	if a.meetMgr != nil && a.meetSnap.Translate != "" {
		a.applyMeetingTarget(a.meetingTranslateTarget())
	}
}

func (a *app) saveMeetingTarget(code string) {
	a.updateSettings(func(current *settings.Settings) { current.Features.Meeting.TranslateTarget = code })
}

func (a *app) autosaveMeetingCorrectionStyle(changed, focused bool) {
	a.autosaveState(changed, focused, &a.meetingUI.correction, a.saveMeetingCorrectionStyle)
}

func (a *app) saveMeetingCorrectionStyle() {
	local := &a.meetingUI.correction
	local.dirty = false
	value := strings.TrimSpace(local.text)
	if value == strings.TrimSpace(meeting.DefaultCorrectionStyle) {
		value = ""
	}
	local.seen = value
	if value == "" {
		local.text = meeting.DefaultCorrectionStyle
	}
	if value != a.prefs.Features.Meeting.CorrectionStyle {
		a.updateSettings(func(current *settings.Settings) { current.Features.Meeting.CorrectionStyle = value })
	}
}

func (a *app) resetMeetingCorrectionStyle() {
	a.meetingUI.correction.text = meeting.DefaultCorrectionStyle
	a.saveMeetingCorrectionStyle()
}

func b2s(value bool) string {
	if value {
		return "1"
	}
	return "0"
}

func (a *app) setMeetingLiveSpeakers(enabled bool) {
	a.speakerSetupGeneration++
	a.enableSpeakersOnInstall = false
	if enabled && a.models != nil && !a.models.Installed(models.SpeakerDiarization) {
		if a.models.Status(models.SpeakerDiarization).OnDisk {
			a.reuseMeetingSpeakerModel()
			return
		}
		// Download registers the job synchronously and runs the transfer on
		// its own goroutine. Only the meeting button opts into activation.
		if err := a.models.Download(models.SpeakerDiarization); err != nil {
			a.toast(i18n.T("Could not download the speaker model: %v", err))
			return
		}
		a.enableSpeakersOnInstall = true
		a.modelsChanged()
		return
	}
	a.applyMeetingLiveSpeakers(enabled)
}

func (a *app) applyMeetingLiveSpeakers(enabled bool) {
	a.updateSettings(func(current *settings.Settings) { current.Features.Meeting.LiveSpeakers = enabled })
	if a.meetMgr != nil {
		a.meetMgr.RefreshLiveSpeakers()
	}
}

// Download skips files installed by another app. Claim them off the UI thread.
func (a *app) reuseMeetingSpeakerModel() {
	m, generation := a.models, a.speakerSetupGeneration
	a.async(func() {
		err := m.Use(context.Background(), models.SpeakerDiarization)
		a.post(func() {
			if a.speakerSetupGeneration != generation || a.models != m {
				return
			}
			if err != nil {
				a.toast(i18n.T("Could not use the model: %v", err))
			} else if !m.Installed(models.SpeakerDiarization) {
				// Use skips a model if its owner removed it since the click.
				a.toast(i18n.T("The speaker model is no longer available."))
			} else {
				a.applyMeetingLiveSpeakers(true)
			}
			a.modelsChanged()
		})
	})
}

func (a *app) setExcludeVoiceInputs(enabled bool) {
	a.updateSettings(func(s *settings.Settings) { s.Features.Meeting.ExcludeVoiceInputs = enabled })
}
