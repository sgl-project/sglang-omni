package main

import (
	"slices"

	"github.com/sgl-project/sglang-omni/Voxt/internal/hotkey"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/local"
	"github.com/sgl-project/sglang-omni/Voxt/internal/meeting"
	"github.com/sgl-project/sglang-omni/Voxt/internal/models"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

func (a *app) meetingSettingsKey() string {
	meeting := a.prefs.Features.Meeting
	return b2s(meeting.HideFromSharing) + "|" + b2s(meeting.NoDetect) + "|" + b2s(meeting.AutoStart) + "|" + b2s(meeting.NoCaptionOffer)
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
	local.hide = a.prefs.Features.Meeting.HideFromSharing
	local.detect = !a.prefs.Features.Meeting.NoDetect
	local.auto = a.prefs.Features.Meeting.AutoStart
	local.captions = !a.prefs.Features.Meeting.NoCaptionOffer
}

func (a *app) meetingSettingsModel() settingsMeetingViewState {
	a.meetingSettingsSync()
	meeting := a.prefs.Features.Meeting
	meeting.HideFromSharing = a.meetingUI.hide
	meeting.NoDetect = !a.meetingUI.detect
	meeting.AutoStart = a.meetingUI.auto
	meeting.NoCaptionOffer = !a.meetingUI.captions
	readyASR := a.installed(local.ASR)
	shownASR := slices.DeleteFunc(slices.Clone(readyASR), func(model local.Model) bool { return a.modelHidden(model.ID) })
	automaticASR, _ := local.Choose(a.meetingAutomaticASR(readyASR), "")
	state := buildSettingsMeetingViewState(i18n.CurrentTranslator(), settingsMeetingStateInput{
		SpokenAuto: session.MainLanguage(a.prefs, i18n.Locale()), Meeting: meeting, ReadyASR: readyASR, ShownASR: shownASR, AutomaticASR: automaticASR, ANE: a.meetingANEInput(), ReadyLLM: a.installed(local.LLM), CorrectionText: a.meetingUI.correction.text,
	})
	state.Shortcuts = buildFeatureShortcutsViewState(i18n.CurrentTranslator(), featureShortcutStateInput{
		Feature: hotkey.Meeting, Features: a.prefs.Features, HotkeysInstalled: a.hotkeys.Installed, Recording: a.keyRec.keyRecording,
	})
	return state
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
	if !detect && a.ask.key != "" {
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

// setMeetingASR chooses a meeting's speech model; one for the Neural Engine
// takes over once it is ready.
func (a *app) setMeetingASR(speechModelID string) {
	if model, ok := models.Lookup(speechModelID); ok && model.NeuralEngine() {
		a.useMeetingANE(speechModelID)
		return
	}
	a.aneWanted = false
	if a.prefs.Features.Meeting.PowerSaving {
		if a.setMeetingPowerSaving(false); a.prefs.Features.Meeting.PowerSaving {
			return // a meeting is on
		}
	}
	a.updateSettings(func(current *settings.Settings) { current.Features.Meeting.ASR = speechModelID })
}

// setMeetingSpeakers picks when a meeting tells speakers apart. A meeting that
// is recording reads it again when it ends: turned on midway, its system
// track is recognised again after the end.
func (a *app) setMeetingSpeakers(when string) {
	after := when == speakersAfter
	if !after {
		a.setVoiceMatching(false)
	}
	a.updateSettings(func(current *settings.Settings) { current.Features.Meeting.Speakers = after })
	a.applyMeetingLiveSpeakers(when == speakersLive)
}

// downloadMeetingSpeakerModel fetches the model Tell speakers apart needs, or
// takes the copy another app has.
func (a *app) downloadMeetingSpeakerModel() {
	id := meetingSpeakerModelID(a.prefs.Features.Meeting)
	a.speakersWanted = id
	if a.modelStatus[id].Downloading {
		return
	}
	if a.modelStatus[id].OnDisk {
		a.useModel(id)
		return
	}
	a.downloadModel(id)
}

// meetingSpeakersInstalled runs when the models change: once the model asked
// for is there, speakers are told apart.
func (a *app) meetingSpeakersInstalled(before map[string]models.Status) {
	id := a.speakersWanted
	completed := false
	if id != "" && !a.modelStatus[id].Downloading {
		if a.modelStatus[id].Installed {
			a.toast(i18n.T("Downloaded. Speakers are told apart."))
			a.speakersWanted = ""
			completed = true
		} else if a.modelStatus[id].Err != nil {
			a.speakersWanted = ""
			completed = true
		}
	}
	// The model can also be installed from Models, without speakersWanted.
	// Refresh this meeting on every relevant status change so its warning
	// disappears and later segments get live labels without a restart.
	was, now := before[models.SpeakerDiarization], a.modelStatus[models.SpeakerDiarization]
	changed := was.Installed != now.Installed || was.Downloading != now.Downloading || (was.Err == nil) != (now.Err == nil)
	if (changed || completed) && a.meetMgr != nil {
		a.meetMgr.RefreshLiveSpeakers()
	}
}

// setMeetingLanguage sets the language meetings are in, "" for the one the user mostly speaks.
func (a *app) setMeetingLanguage(code string) {
	a.updateSettings(func(current *settings.Settings) { current.Features.Meeting.Lang = code })
}

func (a *app) setMeetingLLM(languageModelID string) {
	a.updateSettings(func(current *settings.Settings) { current.Features.Meeting.LLM = languageModelID })
}

func b2s(value bool) string {
	if value {
		return "1"
	}
	return "0"
}

func (a *app) applyMeetingLiveSpeakers(enabled bool) {
	a.updateSettings(func(current *settings.Settings) { current.Features.Meeting.LiveSpeakers = enabled })
	if a.meetMgr != nil {
		a.meetMgr.RefreshLiveSpeakers()
	}
}
