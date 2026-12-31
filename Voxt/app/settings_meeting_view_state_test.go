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
// installed; what is missing has a row of its own, with Download.
func TestMeetingSpeakersChoice(t *testing.T) {
	after, live := settings.Meeting{Speakers: true}, settings.Meeting{LiveSpeakers: true}
	moss := func(s models.Status) map[string]models.Status { return map[string]models.Status{models.ASRMoss: s} }
	small := func(s models.Status) map[string]models.Status {
		return map[string]models.Status{models.SpeakerDiarization: s}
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
		{"live, no model", live, nil, "As they speak", "199 MB, on this Mac. Up to eight voices"},
		{"downloading", live, small(models.Status{Downloading: true, Done: 42, Total: 100}), "As they speak", "Downloading speaker model… 42%"},
		{"failed", live, small(models.Status{Err: errors.New("offline")}), "As they speak", "The speaker model did not download"},
	} {
		state := buildSettingsMeetingViewState(i18n.NewTranslator("en"), settingsMeetingStateInput{Meeting: test.meeting, ANE: meetingANEInput{Status: test.status}})
		if !liveSpeakersOn(runtime.GOOS) {
			state.SpeakerModel = nil // the Mac's choice, as macOS builds it
			state.buildMeetingSpeakersOn("darwin", i18n.NewTranslator("en"), test.meeting, test.status)
		}
		note := ""
		if state.SpeakerModel != nil {
			note = state.SpeakerModel.Note
		}
		if state.Speakers.Value != test.value || note != test.note {
			t.Errorf("%s: %q, note %q, want %q, %q", test.name, state.Speakers.Value, note, test.value, test.note)
		}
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

// TestMeetingSpeakersOnWindows: Windows cannot run the live speaker
// model (Core ML, through a Swift program), so it does not offer As they
// speak, a live choice brought from a Mac shows Off with no download, and
// a meeting never asks for live labels.
func TestMeetingSpeakersOnWindows(t *testing.T) {
	translator := i18n.NewTranslator("en")
	installed := map[string]models.Status{models.SpeakerDiarization: {Installed: true}}
	values := func(state settingsMeetingViewState) []string {
		var got []string
		for _, option := range state.Speakers.Options {
			got = append(got, option.Value)
		}
		return got
	}
	var windows, mac settingsMeetingViewState
	windows.buildMeetingSpeakersOn("windows", translator, settings.Meeting{LiveSpeakers: true}, nil)
	if got := values(windows); !slices.Equal(got, []string{speakersOff, speakersAfter}) {
		t.Errorf("windows offers %q", got)
	}
	if windows.Speakers.Value != "Off" || windows.SpeakerModel != nil {
		t.Errorf("windows live from a Mac: %q, %+v", windows.Speakers.Value, windows.SpeakerModel)
	}
	mac.buildMeetingSpeakersOn("darwin", translator, settings.Meeting{LiveSpeakers: true}, installed)
	if got := values(mac); !slices.Equal(got, []string{speakersOff, speakersLive, speakersAfter}) || mac.Speakers.Value != "As they speak" {
		t.Errorf("macOS offers %q, shows %q", got, mac.Speakers.Value)
	}
	if liveSpeakersOn("windows") || !liveSpeakersOn("darwin") {
		t.Error("live speakers: windows on or macOS off")
	}
	if runtime.GOOS == "windows" {
		a, _, _ := newTestApp(t)
		a.updateSettings(func(s *settings.Settings) { s.Features.Meeting.LiveSpeakers = true })
		if a.meetingSpeakerReady() {
			t.Error("the live speaker model is ready on windows")
		}
	}
}
