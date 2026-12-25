package main

import (
	"net/url"
	"reflect"
	"strings"

	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/local"
	"github.com/sgl-project/sglang-omni/Voxt/internal/providers"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

// What the settings ask of the running SGLive (sglive_seam.go). Tests replace them.
var (
	sgliveBarNow   = (*app).sgliveNow
	sgliveHears    = (*app).sgliveRecognizer
	sgliveBarOpen  = (*app).openSGLive
	sgliveBarClose = (*app).closeSGLive
)

func (a *app) updateSGLive(change func(*settings.SGLive)) {
	a.updateSettings(func(s *settings.Settings) { change(&s.Features.SGLive) })
	a.sgliveChanged()
}

// setSGLiveOn never opens the bar: only the shortcut or Open does.
func (a *app) setSGLiveOn(on bool) {
	if on == a.prefs.Features.SGLive.On || on && !sgliveShipped() {
		return
	}
	if !on {
		a.stopPictureCheck()
		sgliveBarClose(a)
	}
	a.updateSGLive(func(s *settings.SGLive) { s.On = on })
}

// setSGLiveKeys saves the shortcut, recorded or typed; "" is off.
func (a *app) setSGLiveKeys(keys string) {
	a.settingsForm.sgliveShortcut = keyRow{}
	a.updateSGLive(func(s *settings.SGLive) {
		s.Shortcut = settings.Hotkey{}
		if keys != "" {
			s.Shortcut = settings.Hotkey{Keys: keys, Trigger: settings.TriggerTap}
		}
	})
}

// cloudRecognizerAddress is where a speech service of the user's gets the
// sound, without what a typed address may hide in it.
func (a *app) cloudRecognizerAddress(id string) string {
	p, _ := a.setupOf(local.ASR, id)
	address := strings.TrimSpace(p.Endpoint)
	if address == "" {
		speech, _ := providers.LookupSpeech(id)
		address = speech.EndpointOf(setupModel(local.ASR, p))
	}
	u, err := url.Parse(address)
	if err != nil {
		return ""
	}
	u.User, u.RawQuery, u.Fragment = nil, "", ""
	return u.String()
}

// sgliveAgreed reports what the user allows now: the screen and what they say
// to the model, and everything the microphone hears to the speech service.
// The second is true for a recognizer on this Mac.
func (a *app) sgliveAgreed() (screen, hearing bool) {
	s := a.prefs.Features.SGLive
	id, _, cloud, _ := sgliveHears(a)
	return s.Model.Provider != "" && s.ToldModel == s.Model,
		!cloud || s.ToldRecognizer == id && s.ToldRecognizerAddress == a.cloudRecognizerAddress(id)
}

func (a *app) allowSGLiveScreen() {
	a.updateSGLive(func(s *settings.SGLive) { s.ToldModel = s.Model })
}

func (a *app) allowSGLiveHearing() {
	id, _, cloud, _ := sgliveHears(a)
	if !cloud {
		return
	}
	address := a.cloudRecognizerAddress(id)
	a.updateSGLive(func(s *settings.SGLive) { s.ToldRecognizer, s.ToldRecognizerAddress = id, address })
}

// sgliveSettingsChanged follows a change that SGLive's own settings do not show:
// the services, and the recognizer of Transcribe.
func (a *app) sgliveSettingsChanged(old, new settings.Settings) {
	if old.Features.SGLive != new.Features.SGLive || old.Features.Transcribe.ASR != new.Features.Transcribe.ASR || !reflect.DeepEqual(old.Providers, new.Providers) {
		a.sgliveChanged()
	}
}

func (a *app) openSGLiveBar() {
	if a.sgliveSettingsModel().CanOpen {
		sgliveBarOpen(a, false)
	}
}

func (a *app) sgliveSettingsModel() settingsSGLiveViewState {
	translator := i18n.CurrentTranslator()
	s := a.prefs.Features.SGLive
	input := settingsSGLiveStateInput{
		Features: a.prefs.Features, View: sgliveBarNow(a), Check: a.pictureCheck, Stands: a.pictureModelStands(s.Model),
		Accessibility: a.perms.access, AccessibilityRead: a.perms.checked,
		ScreenRecording: a.perms.screen, ScreenRecordingRead: a.perms.screenRead,
	}
	for _, m := range a.pictureModels() {
		input.Models = append(input.Models, settingsLanguageViewState{Code: pictureModelCode(m), Label: pictureModelLabel(m)})
	}
	input.Microphone = a.perms.mic
	input.ScreenAgreed, input.HearingAgreed = a.sgliveAgreed()
	var id string
	id, input.Recognizer, input.Cloud, input.RecognizerReady = sgliveHears(a)
	if input.Cloud {
		input.RecognizerAddress = a.cloudRecognizerAddress(id)
	}
	state := buildSettingsSGLiveViewState(translator, input)
	keys := s.Shortcut.Keys
	if row := a.settingsForm.sgliveShortcut; row.custom {
		keys = row.text
	}
	state.Recorder = buildKeyRecorderViewState(translator, a.helperRecordsKeys(), keys)
	state.Recorder.RawKeys = s.Shortcut.Keys
	return state
}
