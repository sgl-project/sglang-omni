package main

import (
	"slices"
	"strings"

	"github.com/sgl-project/sglang-omni/Voxt/internal/compose"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/local"
	"github.com/sgl-project/sglang-omni/Voxt/internal/meeting"
	"github.com/sgl-project/sglang-omni/Voxt/internal/models"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

type settingsMeetingViewState struct {
	ExcludeVoiceInputs           bool                        `json:"exclude_voice_inputs,omitempty"`
	VoiceMatching                bool                        `json:"voice_matching,omitempty"`
	LiveSpeakers                 bool                        `json:"live_speakers"`
	SpeakerReady                 bool                        `json:"speaker_ready"`
	SpeakerOnDisk                bool                        `json:"speaker_on_disk,omitempty"`
	SpeakerDownloading           bool                        `json:"speaker_downloading"`
	SpeakerProgress              int                         `json:"speaker_progress"`
	SpeakerFailed                bool                        `json:"speaker_failed"`
	CaptureModeOptions           []settingsLanguageViewState `json:"capture_mode_options"`
	CaptureModeSelected          string                      `json:"capture_mode_selected"`
	DetectMeetings               bool                        `json:"detect_meetings"`
	AutoStart                    bool                        `json:"auto_start"`
	HideFromSharing              bool                        `json:"hide_from_sharing"`
	ASROptions                   []settingsLanguageViewState `json:"asr_options"`
	ASRSelected                  string                      `json:"asr_selected"`
	ASRDisabled                  bool                        `json:"asr_disabled"`
	SpokenLanguageOptions        []settingsLanguageViewState `json:"spoken_language_options"`
	SpokenLanguageSelected       string                      `json:"spoken_language_selected"`
	LLMOptions                   []settingsLanguageViewState `json:"llm_options"`
	LLMSelected                  string                      `json:"llm_selected"`
	TranslateOptions             []settingsLanguageViewState `json:"translate_options"`
	TranslateSelected            string                      `json:"translate_selected"`
	PresentationSeconds          int                         `json:"presentation_seconds,omitempty"`
	NoLLM                        bool                        `json:"no_llm"`
	CorrectionStyle              string                      `json:"correction_style"`
	CorrectionStyleResetDisabled bool                        `json:"correction_style_reset_disabled"`
	// Speakers holds the speaker label choices and what each costs.
	Speakers featureSelectViewState `json:"speakers"`
}

type settingsMeetingStateInput struct {
	VoiceMatching                                                  bool
	SpeakerReady, SpeakerOnDisk, SpeakerDownloading, SpeakerFailed bool
	SpeakerProgress                                                int
	Meeting                                                        settings.Meeting
	ReadyASR                                                       []local.Model
	ShownASR                                                       []local.Model
	// AutomaticASR is the speech model a meeting on Automatic opens: the
	// language gate's first for the meeting's language (meetingTrackASR's
	// rule), so "now:" never names a model the gate would skip (#4067).
	AutomaticASR   local.Model
	ReadyLLM       []local.Model
	CorrectionText string
	// AutomaticTranslate is the language live translation's Automatic
	// writes in: Translate's (session.TranslateTarget).
	AutomaticTranslate string
}

func buildSettingsMeetingViewState(translator *i18n.Translator, input settingsMeetingStateInput) settingsMeetingViewState {
	state := settingsMeetingViewState{
		ExcludeVoiceInputs:  input.Meeting.ExcludeVoiceInputs,
		VoiceMatching:       input.VoiceMatching,
		LiveSpeakers:        input.Meeting.LiveSpeakers,
		PresentationSeconds: input.Meeting.PresentationSeconds,
		SpeakerReady:        input.SpeakerReady, SpeakerOnDisk: input.SpeakerOnDisk, SpeakerDownloading: input.SpeakerDownloading, SpeakerProgress: input.SpeakerProgress, SpeakerFailed: input.SpeakerFailed,
		CaptureModeOptions: []settingsLanguageViewState{
			{Label: translator.T("Full meeting (microphone and system audio)")},
			{Code: "translate", Label: translator.T("Live translation (each line with its translation)")},
			{Code: "captions", Label: translator.T("Subtitles (captions with their translation)")},
			{Code: "recording", Label: translator.T("Recording (microphone only)")},
		},
		DetectMeetings:               !input.Meeting.NoDetect,
		AutoStart:                    input.Meeting.AutoStart,
		HideFromSharing:              input.Meeting.HideFromSharing,
		ASRDisabled:                  len(input.ReadyASR) == 0,
		NoLLM:                        len(input.ReadyLLM) == 0,
		CorrectionStyle:              input.CorrectionText,
		CorrectionStyleResetDisabled: input.Meeting.CorrectionStyle == "" && strings.TrimSpace(input.CorrectionText) == strings.TrimSpace(meeting.DefaultCorrectionStyle),
		Speakers:                     meetingSpeakersChoice(translator, input.Meeting.Speakers, slices.ContainsFunc(input.ReadyASR, func(m local.Model) bool { return m.ID == models.ASRMoss })),
	}
	if input.Meeting.Mode == "subtitles" {
		// Saved before captions: system audio only. Kept until the user picks another.
		state.CaptureModeOptions = append(state.CaptureModeOptions, settingsLanguageViewState{Code: "subtitles", Label: translator.T("System audio only")})
	}
	state.CaptureModeSelected = state.CaptureModeOptions[0].Label
	for _, option := range state.CaptureModeOptions {
		if option.Code == input.Meeting.Mode {
			state.CaptureModeSelected = option.Label
		}
	}

	automaticASR := translator.T("Automatic")
	if input.AutomaticASR.ID != "" {
		automaticASR = translator.T("Automatic (now: %s)", input.AutomaticASR.Name)
	}
	state.ASRSelected = automaticASR
	state.ASROptions = append(state.ASROptions, settingsLanguageViewState{Label: automaticASR})
	for _, model := range input.ShownASR {
		state.ASROptions = append(state.ASROptions, settingsLanguageViewState{Code: model.ID, Label: model.Name})
	}
	for _, model := range input.ReadyASR {
		if model.ID == input.Meeting.ASR {
			state.ASRSelected = model.Name
			break
		}
	}

	state.SpokenLanguageOptions = append(state.SpokenLanguageOptions, settingsLanguageViewState{Label: translator.T("Same as the main language")})
	for _, code := range mainLanguages {
		state.SpokenLanguageOptions = append(state.SpokenLanguageOptions, settingsLanguageViewState{Code: code, Label: settingsLanguageLabel(translator, code)})
	}
	state.SpokenLanguageSelected = state.SpokenLanguageOptions[0].Label
	for _, option := range state.SpokenLanguageOptions[1:] {
		if option.Code == input.Meeting.Lang {
			state.SpokenLanguageSelected = option.Label
		}
	}

	state.LLMSelected = translator.T("Automatic")
	state.LLMOptions = append(state.LLMOptions, settingsLanguageViewState{Label: state.LLMSelected})
	for _, model := range input.ReadyLLM {
		state.LLMOptions = append(state.LLMOptions, settingsLanguageViewState{Code: model.ID, Label: model.Name})
	}
	if model, ok := local.Choose(input.ReadyLLM, input.Meeting.LLM); ok {
		state.LLMSelected = model.Name
	}

	automaticTarget := translator.T("Automatic")
	if input.AutomaticTranslate != "" {
		automaticTarget = translator.T("Automatic (now: %s)", compose.LanguageName(input.AutomaticTranslate, translator.Locale()))
	}
	state.TranslateSelected = automaticTarget
	state.TranslateOptions = append(state.TranslateOptions, settingsLanguageViewState{Label: automaticTarget})
	for _, code := range compose.TargetLanguages {
		option := settingsLanguageViewState{Code: code, Label: compose.LanguageName(code, translator.Locale())}
		state.TranslateOptions = append(state.TranslateOptions, option)
		if code == input.Meeting.TranslateTarget {
			state.TranslateSelected = option.Label
		}
	}
	return state
}

// meetingSpeakersChoice shows the speaker label choices, off first.
// The effects come from replaying one 52-minute meeting on a remote language model.
// Without MTD installed the labels cannot be on: it shows off, and says why.
func meetingSpeakersChoice(translator *i18n.Translator, on, mtd bool) featureSelectViewState {
	state := featureSelectViewState{Options: []featureOptionViewState{
		{Label: translator.T("Off: the fastest summary"), Short: translator.T("MOSS off"), Value: "off",
			Note: translator.T("Both tracks are recognised while the meeting records, so the summary is ready soon after it ends."),
			Effects: []string{
				translator.T("After it ends: the summary in about 20 s (19–27 s in the test)."),
				translator.T("Fewer recognition errors than with labels in the test."),
				translator.T("Live speaker labels work independently."),
			}},
		{Label: translator.T("On: label speakers"), Short: translator.T("Speaker labels"), Value: "on",
			Note: translator.T("MOSS-Transcribe-Diarize numbers remote speakers after the meeting."),
			Effects: []string{
				translator.T("After it ends: about 85 s before the summary."),
				translator.T("More recognition errors in the test, and fewer names and terms right."),
				translator.T("Needs MOSS-Transcribe-Diarize, and Chinese or English as the spoken language."),
			}},
	}}
	state.Value = state.Options[0].Label
	if !mtd {
		state.Options[0].Note = translator.T("Post-meeting labels need MOSS-Transcribe-Diarize. Install it in Speech models.")
		return state
	}
	if on {
		state.Value = state.Options[1].Label
	}
	return state
}
