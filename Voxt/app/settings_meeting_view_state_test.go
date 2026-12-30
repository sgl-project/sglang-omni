package main

import (
	"encoding/json"
	"errors"
	"runtime"
	"slices"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/local"
	"github.com/sgl-project/sglang-omni/Voxt/internal/meeting"
	"github.com/sgl-project/sglang-omni/Voxt/internal/models"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

func TestMeetingSettingsViewState(t *testing.T) {
	translator := i18n.NewTranslator("en")
	readyASR := []local.Model{{ID: "asr-hidden", Name: "Hidden ASR"}, {ID: "asr-shown", Name: "Shown ASR"}}
	input := settingsMeetingStateInput{
		Meeting: settings.Meeting{
			Feature: settings.Feature{ASR: "asr-hidden", LLM: "llm-second"},
			Lang:    "ja", HideFromSharing: true,
		},
		ReadyASR: readyASR,
		ShownASR: readyASR[1:],
		// The app side picks the Automatic model (meetingSettingsModel);
		// the builder only names it.
		AutomaticASR: readyASR[0],
		ReadyLLM:     []local.Model{{ID: "llm-first", Name: "First LLM"}, {ID: "llm-second", Name: "Second LLM"}},
	}
	state := buildSettingsMeetingViewState(translator, input)
	if !state.HideFromSharing {
		t.Fatal("screen-sharing privacy was not carried into view state")
	}
	wantASROptions := []settingsLanguageViewState{
		{Label: "Automatic (now: Hidden ASR)"},
		{Code: "asr-shown", Label: "Shown ASR"},
	}
	if !slices.Equal(state.ASROptions, wantASROptions) || state.ASRSelected != "Hidden ASR" {
		t.Fatalf("ASR options %+v, selected %q", state.ASROptions, state.ASRSelected)
	}
	if state.LLMSelected != "Second LLM" || settingsLanguageCode(state.LLMSelected, state.LLMOptions) != "llm-second" {
		t.Fatalf("LLM options %+v, selected %q", state.LLMOptions, state.LLMSelected)
	}
	input.Meeting.LLM = ""
	if selected := buildSettingsMeetingViewState(translator, input).LLMSelected; selected != "First LLM" {
		t.Fatalf("default LLM label %q", selected)
	}
	if _, err := json.Marshal(state); err != nil {
		t.Fatal(err)
	}

	empty := buildSettingsMeetingViewState(translator, settingsMeetingStateInput{})
	if !empty.ASRDisabled || !empty.NoLLM || empty.ASRSelected != "Automatic" || empty.LLMSelected != "Automatic" {
		t.Fatalf("no-model state %+v", empty)
	}
	input.CorrectionText = meeting.DefaultCorrectionStyle
	input.Meeting.CorrectionStyle = ""
	if !buildSettingsMeetingViewState(translator, input).CorrectionStyleResetDisabled {
		t.Fatal("the default correction style should disable Reset")
	}
	input.CorrectionText = "Keep the original tone."
	if buildSettingsMeetingViewState(translator, input).CorrectionStyleResetDisabled {
		t.Fatal("an edited correction style should enable Reset")
	}
}

// Tell speakers apart shows the saved choice whether or not its model is
// installed; what is missing has a row of its own, with Download. Each
// platform has its own live model: Core ML's on a Mac, Sortformer on Windows.
func TestMeetingSpeakersChoice(t *testing.T) {
	after, live := settings.Meeting{Speakers: true}, settings.Meeting{LiveSpeakers: true}
	moss := func(s models.Status) map[string]models.Status { return map[string]models.Status{models.ASRMoss: s} }
	for goos, missing := range map[string]string{
		"darwin":  "199 MB, on this Mac. Up to eight voices",
		"windows": "236 MB, on this PC. Up to four voices",
	} {
		small := func(s models.Status) map[string]models.Status {
			return map[string]models.Status{models.LiveSpeakerModel(goos): s}
		}
		for _, test := range []struct {
			name    string
			meeting settings.Meeting
			status  map[string]models.Status
			value   string
			note    string
		}{
			{"off", settings.Meeting{}, nil, "Off", ""},
			{"after", after, moss(models.Status{Installed: true}), "After", ""},
			{"after, no model", after, nil, "After", i18n.Platform("2.1 GB, on this Mac. Chinese or English only", "2.1 GB, on this PC. Chinese or English only")},
			{"live", live, small(models.Status{Installed: true}), "As they speak", ""},
			{"live, no model", live, nil, "As they speak", missing},
			{"live, the other platform's model", live, map[string]models.Status{models.SpeakerDiarization: {Installed: true}, models.SpeakerSortformer: {Installed: true}}, "As they speak", ""},
			{"downloading", live, small(models.Status{Downloading: true, Done: 42, Total: 100}), "As they speak", "Downloading speaker model… 42%"},
			{"failed", live, small(models.Status{Err: errors.New("offline")}), "As they speak", "The speaker model did not download"},
		} {
			var state settingsMeetingViewState
			state.buildMeetingSpeakersOn(goos, i18n.NewTranslator("en"), test.meeting, test.status)
			note := ""
			if state.SpeakerModel != nil {
				note = state.SpeakerModel.Note
			}
			if state.Speakers.Value != test.value || note != test.note {
				t.Errorf("%s %s: %q, note %q, want %q, %q", goos, test.name, state.Speakers.Value, note, test.value, test.note)
			}
		}
	}
	state := buildSettingsMeetingViewState(i18n.NewTranslator("en"), settingsMeetingStateInput{Meeting: live, ANE: meetingANEInput{Status: map[string]models.Status{models.LiveSpeakerModel(runtime.GOOS): {Installed: true}}}})
	if state.Speakers.Value != "As they speak" || state.SpeakerModel != nil {
		t.Errorf("this platform's installed model: %q, %+v", state.Speakers.Value, state.SpeakerModel)
	}
}

// The speech model of a meeting cannot change under it.
func TestMeetingSpeechModelWaitsForTheMeeting(t *testing.T) {
	ready := []local.Model{{ID: "asr", Name: "ASR"}}
	state := buildSettingsMeetingViewState(i18n.NewTranslator("en"), settingsMeetingStateInput{ReadyASR: ready, ANE: meetingANEInput{MeetingActive: true}})
	if !state.ASRDisabled || state.ASRNote != "You can change it once the meeting ends" {
		t.Fatalf("while recording: %+v", state)
	}
}

// TestMeetingSpeakersOnWindows: Windows labels speakers as they speak
// with Sortformer, so it offers As they speak as macOS does, a live
// choice brought from a Mac stays on and asks for Sortformer, and a
// meeting asks for live labels once Sortformer, not Core ML's model, is in.
func TestMeetingSpeakersOnWindows(t *testing.T) {
	translator := i18n.NewTranslator("en")
	values := func(state settingsMeetingViewState) []string {
		var got []string
		for _, option := range state.Speakers.Options {
			got = append(got, option.Value)
		}
		return got
	}
	for _, goos := range []string{"windows", "darwin"} {
		var state settingsMeetingViewState
		state.buildMeetingSpeakersOn(goos, translator, settings.Meeting{LiveSpeakers: true}, map[string]models.Status{models.LiveSpeakerModel(goos): {Installed: true}})
		if got := values(state); !slices.Equal(got, []string{speakersOff, speakersLive, speakersAfter}) || state.Speakers.Value != "As they speak" {
			t.Errorf("%s offers %q, shows %q", goos, got, state.Speakers.Value)
		}
	}
	if models.LiveSpeakerModel("windows") != models.SpeakerSortformer || models.LiveSpeakerModel("darwin") != models.SpeakerDiarization {
		t.Error("live speaker models per platform")
	}
	if id := meetingSpeakerModelID("windows", settings.Meeting{LiveSpeakers: true}); id != models.SpeakerSortformer {
		t.Errorf("windows downloads %s", id)
	}
	if runtime.GOOS == "windows" {
		a, _, _ := newTestApp(t)
		a.updateSettings(func(s *settings.Settings) { s.Features.Meeting.LiveSpeakers = true })
		seedModels(t, a, models.SpeakerDiarization)
		if a.meetingSpeakerReady() {
			t.Error("Core ML's model makes live speakers ready on windows")
		}
		seedModels(t, a, models.SpeakerSortformer)
		if !a.meetingSpeakerReady() || !a.liveMeetingSpeakers(meeting.ModeMeeting) {
			t.Error("Sortformer installed, live speakers are not ready on windows")
		}
	}
}
