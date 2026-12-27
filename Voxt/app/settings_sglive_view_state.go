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

var sgliveStepChoices = settings.SGLiveSteps

const sgliveStopID = hotkey.SGLiveStop

// settingsSGLiveViewState is Settings → SGLive. While it is off, only On counts.
type settingsSGLiveViewState struct {
	On      bool                        `json:"on"`
	Model   string                      `json:"model"`
	Address string                      `json:"address,omitempty"`
	Models  []settingsLanguageViewState `json:"models,omitempty"`
	Check   *sgliveCheckViewState       `json:"check,omitempty"`
	// ModelProblem: the chosen model cannot be used any more.
	ModelProblem string `json:"model_problem,omitempty"`
	// SpeechProblem is what to do while the speech model is not ready.
	SpeechProblem string `json:"speech_problem,omitempty"`
	// Screen and Hearing are the two consents; nil while there is nothing to ask.
	Screen  *sgliveConsentViewState `json:"screen,omitempty"`
	Hearing *sgliveConsentViewState `json:"hearing,omitempty"`

	Key      keyButtonViewState `json:"key"`
	KeysNote string             `json:"keys_note,omitempty"`
	Problems []string           `json:"problems"` // of the open shortcut
	Steps    int                `json:"steps"`    // the most in one task
	// ApproveAll is that only what costs money or cannot be undone asks.
	ApproveAll bool `json:"approve_all,omitempty"`
	// Polish is that a spoken request is cleaned up first.
	Polish        bool   `json:"polish,omitempty"`
	PolishProblem string `json:"polish_problem,omitempty"`

	StopKey      keyButtonViewState `json:"stop_key"`
	StopProblems []string           `json:"stop_problems"`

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
	Recording                     keyRecording
	CanPolish                     bool // a model for the text clean-up is ready
}

func buildSettingsSGLiveViewState(translator *i18n.Translator, in settingsSGLiveStateInput) settingsSGLiveViewState {
	s := in.Features.SGLive
	state := settingsSGLiveViewState{
		On: s.On, Models: in.Models, Model: translator.T("Choose a model"), Check: buildSGLiveCheckViewState(translator, in.Check),
		Problems: uitext.HotkeyProblemsFor(translator, in.Features, hotkey.SGLive)[0],
		Steps:    s.Steps(), ApproveAll: s.ApproveAll, Polish: s.Polish,
	}
	if s.Polish && !in.CanPolish {
		state.PolishProblem = translator.T("No model for text clean-up is ready, so SGLive acts on your words as you say them.")
	}
	keys := translator.T("Not set")
	if s.Shortcut.Keys != "" {
		keys = uitext.HotkeyTextFor(translator, s.Shortcut.Keys)
		if hotkey.NeedsTap(s.Shortcut) {
			state.KeysNote = translator.T("Works only with Accessibility access.")
		}
	}
	state.Key = buildKeyButtonViewState(translator, in.Recording, hotkey.ID(hotkey.SGLive, 0), "SGLive", keys)
	stop := translator.T("Not set")
	if stop = uitext.HotkeyTextFor(translator, settings.SGLiveStopShortcut(s)); stop == "" {
		stop = translator.T("Not set")
	}
	state.StopKey = buildKeyButtonViewState(translator, in.Recording, sgliveStopID, translator.T("Stop"), stop)
	state.StopProblems = sgliveStopProblems(translator, in.Features)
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
			state.Screen = buildSGLiveScreenConsent(translator, s, in.ScreenAgreed)
		}
	}
	switch {
	case in.RecognizerReady:
	case in.Recognizer == "":
		state.SpeechProblem = translator.T("SGLive needs a speech model to hear you. Download one, or set up an online service.")
	default:
		state.SpeechProblem = translator.T("This speech model is not ready. Finish its setup, or choose another one for Transcribe.")
	}
	if in.Cloud && in.RecognizerReady {
		state.Hearing = &sgliveConsentViewState{
			Name: in.Recognizer, Address: in.RecognizerAddress, Allowed: in.HearingAgreed,
			Text: translator.T("While the microphone is on, everything it hears is sent to this service, also when you do not speak to SGLive and when other people talk."),
		}
	}
	buildSGLiveStatus(translator, in, &state)
	state.Permission = buildSGLivePermission(translator, in.View)
	return state
}

// sgliveStopProblems checks the gateway-only stop shortcut against every
// other shortcut. The open shortcut is left out: sharing it is intentional.
func sgliveStopProblems(translator *i18n.Translator, features settings.Features) []string {
	probe := features
	probe.SGLive.On = true
	probe.Cancel = settings.Hotkey{}          // Voxt's cancel and the gateway's stop may both be Escape
	probe.SGLive.Shortcut = settings.Hotkey{} // sharing the open shortcut is allowed
	probe.SGLive.StopShortcut = settings.Hotkey{}
	probe.SGLive.Shortcut = settings.Hotkey{Keys: settings.SGLiveStopShortcut(features.SGLive), Trigger: settings.TriggerTap}
	var out []string
	for _, p := range hotkey.Check(probe) {
		switch {
		case p.Feature == hotkey.SGLive && p.Index == 0:
			if p.Code == hotkey.ProblemBareKey {
				continue // the stop shortcut is taken only while the gateway runs
			}
			out = append(out, uitext.HotkeyProblemTextFor(translator, p))
		case p.Code == hotkey.ProblemConflict && p.Other == hotkey.SGLive:
			out = append(out, translator.T("%s has the same keys and trigger, so only one of them works.", uitext.FeatureTitleFor(translator, p.Feature)))
		}
	}
	return out
}

func buildSGLiveScreenConsent(translator *i18n.Translator, s settings.SGLive, allowed bool) *sgliveConsentViewState {
	model := s.Model
	text := translator.T("While SGLive works, it sends this model what you say, pictures of your whole screen, and the names of buttons, windows and apps. Close anything you do not want to share.")
	if u, err := url.Parse(model.BaseURL); err == nil && core.IsLoopback(u.Hostname()) {
		text += " " + translator.T("This data goes to a server on this Mac.")
	}
	asks := translator.T("SGLive can click and type in your apps, and sends most messages without asking. It asks before it pays, orders, transfers money or deletes for good, and sometimes when it is not sure, but it can miss one.")
	if s.ApproveAll {
		asks = translator.T("SGLive can click and type in your apps, and sends and submits without asking. It asks before it pays, orders, transfers money or deletes for good, but it can miss one.")
	}
	return &sgliveConsentViewState{
		Name: pictureModelLabel(model), Address: model.BaseURL, Allowed: allowed,
		Text: text + "\n" + asks,
	}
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
