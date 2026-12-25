package main

import (
	"net/url"

	"github.com/sgl-project/sglang-omni/Voxt/internal/core"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
	"github.com/sgl-project/sglang-omni/Voxt/internal/hotkey"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/uitext"
)

// settingsSGLiveViewState is Settings → SGLive. While it is off, only On counts.
type settingsSGLiveViewState struct {
	On      bool                        `json:"on"`
	Model   string                      `json:"model"`
	Address string                      `json:"address,omitempty"`
	Models  []settingsLanguageViewState `json:"models,omitempty"`
	Check   *sgliveCheckViewState       `json:"check,omitempty"`
	// ModelProblem: the chosen model cannot be used any more.
	ModelProblem string                    `json:"model_problem,omitempty"`
	Recognizer   sgliveRecognizerViewState `json:"recognizer"`
	// Screen and Hearing are the two consents; nil while there is nothing to ask.
	Screen  *sgliveConsentViewState `json:"screen,omitempty"`
	Hearing *sgliveConsentViewState `json:"hearing,omitempty"`

	Keys       string                    `json:"keys"` // as the list names it
	KeysNote   string                    `json:"keys_note,omitempty"`
	KeyOptions []notesKeyOptionViewState `json:"key_options"`
	Recorder   keyRecorderViewState      `json:"recorder"`
	Problems   []string                  `json:"problems"` // of the shortcut

	Status string `json:"status"`
	// Problem is SGLive's own; Next is what still has to be done here first.
	Problem  string `json:"problem,omitempty"`
	Next     string `json:"next,omitempty"`
	Starting bool   `json:"starting,omitempty"`
	CanOpen  bool   `json:"can_open,omitempty"`
	CanClose bool   `json:"can_close,omitempty"`
	Failed   bool   `json:"failed,omitempty"`
	// Permission is the one that is missing.
	Permission *sglivePermissionViewState `json:"permission,omitempty"`
	// Notes are where SGLive does not follow Voxt.
	Notes []string `json:"notes,omitempty"`
}

type sgliveRecognizerViewState struct {
	Name  string `json:"name,omitempty"`
	Note  string `json:"note"`
	Ready bool   `json:"ready"`
}

type sgliveConsentViewState struct {
	Name    string `json:"name"`
	Address string `json:"address"`
	Text    string `json:"text"`
	Allowed bool   `json:"allowed"`
}

type sglivePermissionViewState struct {
	Title string                 `json:"title"`
	Row   permissionRowViewState `json:"row"`
}

type settingsSGLiveStateInput struct {
	Features                      settings.Features
	View                          sgliveView
	Models                        []settingsLanguageViewState
	Check                         *pictureCheck
	Stands                        bool // the chosen model's service is as it was
	Recognizer, RecognizerAddress string
	Cloud, RecognizerReady        bool
	ScreenAgreed, HearingAgreed   bool
	OwnMicrophones, OwnProxy      bool // the user chose some for Voxt
}

func buildSettingsSGLiveViewState(translator *i18n.Translator, in settingsSGLiveStateInput) settingsSGLiveViewState {
	s := in.Features.SGLive
	state := settingsSGLiveViewState{
		On: s.On, Models: in.Models, Model: translator.T("Choose a model"), Check: buildSGLiveCheckViewState(translator, in.Check),
		Keys: notesChordLabelFor(translator, s.Shortcut.Keys), KeyOptions: notesKeyOptionsFor(translator, s.Shortcut.Keys),
		Problems: uitext.HotkeyProblemsFor(translator, in.Features, hotkey.SGLive)[0],
	}
	if s.Shortcut.Keys == "" {
		state.Keys = translator.T("Off")
	} else if hotkey.NeedsTap(s.Shortcut) {
		state.KeysNote = translator.T("Works only with Accessibility access.")
	}
	shown := s.Model
	if in.Check != nil && in.Check.running {
		shown = in.Check.model
	}
	if shown.Provider != "" {
		state.Model, state.Address = pictureModelLabel(shown), shown.BaseURL
	}
	if s.Model.Provider != "" {
		if !in.Stands {
			state.ModelProblem = translator.T("The service of this model was changed or removed. Choose a model again.")
		} else {
			state.Screen = buildSGLiveScreenConsent(translator, s.Model, in.ScreenAgreed)
		}
	}
	state.Recognizer = buildSGLiveRecognizer(translator, in)
	if in.Cloud && in.RecognizerReady {
		state.Hearing = &sgliveConsentViewState{
			Name: in.Recognizer, Address: in.RecognizerAddress, Allowed: in.HearingAgreed,
			Text: translator.T("While the microphone is on, everything it hears is sent to this service, also when you do not speak to SGLive and when other people talk."),
		}
	}
	buildSGLiveStatus(translator, in, &state)
	state.Permission = buildSGLivePermission(translator, in.View)
	state.Notes = buildSGLiveNotes(translator, in)
	return state
}

func buildSGLiveScreenConsent(translator *i18n.Translator, model settings.TaskModel, allowed bool) *sgliveConsentViewState {
	text := translator.T("While SGLive works, it sends this model what you say, pictures of your whole screen, and the names of buttons, windows and apps. Close anything you do not want to share.")
	if u, err := url.Parse(model.BaseURL); err == nil && core.IsLoopback(u.Hostname()) {
		text += " " + translator.T("This data goes to a server on this Mac.")
	}
	return &sgliveConsentViewState{
		Name: pictureModelLabel(model), Address: model.BaseURL, Allowed: allowed,
		Text: text + "\n" + translator.T("SGLive can click and type in your apps. It asks before it sends, submits, deletes or pays, but it can miss one."),
	}
}

func buildSGLiveRecognizer(translator *i18n.Translator, in settingsSGLiveStateInput) sgliveRecognizerViewState {
	state := sgliveRecognizerViewState{Name: in.Recognizer, Ready: in.RecognizerReady, Note: translator.T("SGLive hears you with the speech model of Transcribe.")}
	switch {
	case in.RecognizerReady:
	case in.Recognizer == "":
		state.Note = translator.T("SGLive needs a speech model to hear you. Download one, or set up an online service.")
	default:
		state.Note = translator.T("This speech model is not ready. Finish its setup, or choose another one for Transcribe.")
	}
	return state
}

// buildSGLiveStatus is the state of the bar, and the one thing to do next.
func buildSGLiveStatus(translator *i18n.Translator, in settingsSGLiveStateInput, state *settingsSGLiveViewState) {
	state.Problem = in.View.Problem
	switch in.View.Phase {
	case sgliveStarting:
		state.Status, state.Starting, state.CanClose = translator.T("Starting…"), true, true
		return
	case sgliveOpen:
		state.CanClose = true
		state.Status = translator.T("Open. The microphone is off.")
		if in.View.Mic {
			state.Status = translator.T("Open. The microphone is on.")
		}
		return
	case sgliveFailed:
		state.Status, state.Failed = translator.T("SGLive stopped."), true
	default:
		state.Status = translator.T("SGLive is closed.")
	}
	switch {
	case in.Features.SGLive.Model.Provider == "" || !in.Stands:
		state.Next = translator.T("First choose a model.")
	case !in.RecognizerReady:
		state.Next = translator.T("First set up a speech model.")
	case !in.ScreenAgreed || !in.HearingAgreed:
		state.Next = translator.T("First read and allow what SGLive sends.")
	default:
		state.CanOpen = true
	}
}

// buildSGLivePermission is the missing permission. A start reads it again and
// again; after that nobody does.
func buildSGLivePermission(translator *i18n.Translator, view sgliveView) *sglivePermissionViewState {
	state := &sglivePermissionViewState{Row: permissionRowViewState{Open: true, Status: translator.T("Check in System Settings")}}
	if view.Phase == sgliveStarting {
		state.Row.Known, state.Row.Status = true, translator.T("Not allowed")
	}
	switch view.Missing {
	case proto.PermissionMicrophone:
		state.Title, state.Row.SettingsURL = translator.T("Microphone"), privacyMicrophone
	case proto.PermissionAccessibility:
		state.Title, state.Row.SettingsURL = translator.T("Accessibility"), privacyAccessibility
	case proto.PermissionScreenRecording:
		state.Title, state.Row.SettingsURL = translator.T("Screen Recording"), privacyScreenCapture
	case proto.PermissionInputMonitoring:
		state.Title, state.Row.SettingsURL = translator.T("Input Monitoring"), privacyListenEvent
	default:
		return nil
	}
	return state
}

func buildSGLiveNotes(translator *i18n.Translator, in settingsSGLiveStateInput) []string {
	var notes []string
	if in.OwnMicrophones {
		notes = append(notes, translator.T("SGLive listens with the microphone set in System Settings → Sound, not with the one chosen in Audio."))
	}
	if in.OwnProxy {
		notes = append(notes, translator.T("SGLive uses the proxy of this Mac, not the one set in Voxt."))
	}
	if translator.Locale() != "zh-Hans" {
		notes = append(notes, translator.T("The bar of SGLive is in Chinese for now. You can still speak English to it, and say “confirm” or “cancel” when it asks."))
	}
	return notes
}
