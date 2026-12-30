package main

import (
	"net/url"
	"reflect"
	"strings"

	"github.com/sgl-project/sglang-omni/Voxt/internal/hotkey"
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
	save := a.savingSettings(func(s *settings.Settings) { change(&s.Features.SGLive) })
	before, done := a.sgliveSave, make(chan struct{})
	a.sgliveSave = done
	a.sgliveEdits = append(a.sgliveEdits, change)
	a.sgliveChanged()
	// Finish the writes in edit order even after the UI loop stops.
	a.async(func() {
		if before != nil {
			<-before
		}
		save()
		a.post(a.sgliveEditSaved)
		close(done)
	})
}

// The store posts its change before the save returns. A failed save or
// a no-op sends no notification, so reconcile once all edits have settled.
func (a *app) sgliveEditSaved() {
	a.sgliveEdits = a.sgliveEdits[1:]
	if len(a.sgliveEdits) != 0 {
		return
	}
	a.sgliveSave = nil
	saved := a.prefs
	saved.Features.SGLive = a.settings.Get().Features.SGLive
	if saved.Features.SGLive != a.prefs.Features.SGLive {
		a.settingsChanged(a.prefs, saved)
	}
}

func (a *app) setSGLiveMeetingVoice(on bool) {
	a.updateSGLive(func(s *settings.SGLive) { s.MeetingVoice = on })
	a.buildTrayMenu()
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
	model := a.prefs.Features.SGLive.Model
	a.updateSGLive(func(s *settings.SGLive) {
		if s.Model == model {
			s.ToldModel = model
		}
	})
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
	// A delayed snapshot must not undo a newer choice or close its bar.
	for _, edit := range a.sgliveEdits {
		edit(&a.prefs.Features.SGLive)
	}
	if old.Features.SGLive.On != a.prefs.Features.SGLive.On {
		a.buildMenu() // its page is in Go
		a.leaveHiddenPage()
	}
	if old.Features.SGLive != new.Features.SGLive || old.Features.Transcribe.ASR != new.Features.Transcribe.ASR || !reflect.DeepEqual(old.Providers, new.Providers) {
		a.sgliveChanged()
	}
}

func (a *app) setSGLiveLargeBar(on bool) {
	a.updateSGLive(func(s *settings.SGLive) { s.LargeBar = on })
}

func (a *app) setSGLiveSteps(steps int) {
	a.updateSGLive(func(s *settings.SGLive) { s.MaxSteps = steps })
}

func (a *app) setSGLiveApproveAll(on bool) {
	a.updateSGLive(func(s *settings.SGLive) { s.ApproveAll = on })
}

func (a *app) setSGLivePolish(on bool) {
	a.updateSGLive(func(s *settings.SGLive) { s.Polish = on })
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
		Recording: a.keyRec.keyRecording, CanPolish: len(local.ForFeature(a.installed(local.LLM), hotkey.Transcribe)) > 0,
	}
	for _, m := range a.pictureModels() {
		input.Models = append(input.Models, settingsLanguageViewState{Code: pictureModelCode(m), Label: pictureModelLabel(m)})
	}
	input.ScreenAgreed, input.HearingAgreed = a.sgliveAgreed()
	var id string
	id, input.Recognizer, input.Cloud, input.RecognizerReady = sgliveHears(a)
	if input.Cloud {
		input.RecognizerAddress = a.cloudRecognizerAddress(id)
	}
	return buildSettingsSGLiveViewState(translator, input)
}
