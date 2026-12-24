package main

import (
	"github.com/sgl-project/sglang-omni/Voxt/internal/hotkey"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/models"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/uitext"
)

type sessionSlotViewState struct {
	Slot     int                  `json:"slot"` // its index in Features.Sessions
	Title    string               `json:"title"`
	Recorder keyRecorderViewState `json:"recorder"`
	Problems []string             `json:"problems"`
}

type settingsExperimentalViewState struct {
	TasksOn   bool `json:"tasks_on,omitempty"`
	TasksBusy bool `json:"tasks_busy,omitempty"`
	// SGLive: tasks go to an SGLive gateway; nil without one.
	SGLive     *sgliveSettingsViewState `json:"sglive,omitempty"`
	Sessions   []sessionSlotViewState   `json:"sessions"`
	SessionsOn bool                     `json:"sessions_on,omitempty"`
	// SessionsUnsaved: sessions are on with Privacy's history off, so
	// they end when Voxt quits.
	SessionsUnsaved bool `json:"sessions_unsaved,omitempty"`
	// Tuning: the thresholds of settings.Tuning (settings_tuning_state.go).
	Tuning []tuningGroupViewState `json:"tuning"`
	// PowerSaving is Power-saving meeting mode's row (meeting_ane.go).
	PowerSaving powerSavingViewState `json:"power_saving"`
}

type sgliveSettingsViewState struct {
	ScreenRecording permissionRowViewState `json:"screen_recording"`
	Accessibility   permissionRowViewState `json:"accessibility"`
}

// buildSGLiveSettingsViewState leaves both permissions unknown. The gateway
// needs them and does not report them, and Voxt's own say nothing about it.
func buildSGLiveSettingsViewState(translator *i18n.Translator) *sgliveSettingsViewState {
	row := permissionRowViewState{Status: translator.T("Check in System Settings"), Tip: translator.T("Voxt cannot read the permissions of another app."), Open: true}
	state := &sgliveSettingsViewState{ScreenRecording: row, Accessibility: row}
	state.ScreenRecording.SettingsURL = privacyScreenCapture
	state.Accessibility.SettingsURL = privacyAccessibility
	return state
}

type settingsExperimentalStateInput struct {
	SGLive            bool // tasks go to an SGLive gateway
	Features          settings.Features
	HelperRecordsKeys bool
	KeepHistory       bool
	Tuning            settings.Tuning
	// PowerSaving: the Neural Engine models' downloads, the chosen one's
	// first load, and whether this build has voxtnew-ane.
	ANEStatus map[string]models.Status
	ANEWarm   aneWarm
	ANEBin    bool
	// ANESpeakers: the loaded engine has Nemotron 3.
	ANESpeakers bool
	// MeetingActive: a meeting is on, so Power-saving's switch waits for it to end.
	MeetingActive bool
}

func buildSettingsExperimentalViewState(translator *i18n.Translator, input settingsExperimentalStateInput) settingsExperimentalViewState {
	state := settingsExperimentalViewState{
		TasksOn:         input.Features.TasksOn,
		SessionsOn:      input.Features.SessionsOn,
		SessionsUnsaved: input.Features.SessionsOn && !input.KeepHistory,
		Tuning:          buildTuningViewState(translator, input.Tuning),
		PowerSaving:     buildPowerSavingViewState(translator, input),
	}
	if input.SGLive {
		state.SGLive = buildSGLiveSettingsViewState(translator)
	}
	for i, id := range hotkey.Sessions {
		if id != hotkey.SessionNext {
			continue // the card's row and the menu bar go to a session; numbers shift as sessions come and go
		}
		recorder := buildKeyRecorderViewState(translator, input.HelperRecordsKeys, input.Features.Sessions[i].Keys)
		if input.Features.Sessions[i].Keys == "" {
			recorder.DisplayedKeys = uitext.HotkeyGlyphs("")
		}
		state.Sessions = append(state.Sessions, sessionSlotViewState{
			Slot:     i,
			Title:    uitext.FeatureTitleFor(translator, id),
			Recorder: recorder,
			Problems: uitext.HotkeyProblemsFor(translator, input.Features, id)[0],
		})
	}
	return state
}
