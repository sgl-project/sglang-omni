package main

import (
	"cmp"
	"runtime"
	"strings"

	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/lang"
	"github.com/sgl-project/sglang-omni/Voxt/internal/local"
	"github.com/sgl-project/sglang-omni/Voxt/internal/meeting"
	"github.com/sgl-project/sglang-omni/Voxt/internal/models"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

type settingsMeetingViewState struct {
	ExcludeVoiceInputs           bool                        `json:"exclude_voice_inputs,omitempty"`
	Shortcuts                    featureShortcutsViewState   `json:"shortcuts"`
	DetectMeetings               bool                        `json:"detect_meetings"`
	AutoStart                    bool                        `json:"auto_start"`
	OfferCaptions                bool                        `json:"offer_captions"`
	HideFromSharing              bool                        `json:"hide_from_sharing"`
	ASROptions                   []settingsLanguageViewState `json:"asr_options"`
	ASRSelected                  string                      `json:"asr_selected"`
	ASRDisabled                  bool                        `json:"asr_disabled"`
	ASRNote                      string                      `json:"asr_note,omitempty"`
	LLMOptions                   []settingsLanguageViewState `json:"llm_options"`
	LLMSelected                  string                      `json:"llm_selected"`
	NoLLM                        bool                        `json:"no_llm"`
	CorrectionStyle              string                      `json:"correction_style"`
	CorrectionStyleResetDisabled bool                        `json:"correction_style_reset_disabled"`
	// Speakers is when the meeting tells speakers apart: off, as they speak, or after it ends.
	Speakers featureSelectViewState `json:"speakers"`
	// SpeakerModel is the model that takes, while it is not installed.
	SpeakerModel *meetingSpeakerModelViewState `json:"speaker_model,omitempty"`
	// Spoken is the language the speech model listens for.
	Spoken featureSelectViewState `json:"spoken"`
}

type meetingSpeakerModelViewState struct {
	Note        string `json:"note"`
	Downloading bool   `json:"downloading,omitempty"`
}

type settingsMeetingStateInput struct {
	Meeting  settings.Meeting
	ReadyASR []local.Model
	ShownASR []local.Model
	// SpokenAuto is the language the user mostly speaks (a code), which a
	// meeting listens for unless the settings name one.
	SpokenAuto string
	// AutomaticASR is the speech model a meeting on Automatic opens: the
	// language gate's first for the meeting's language (meetingTrackASR's
	// rule), so "now:" never names a model the gate would skip (#4067).
	AutomaticASR   local.Model
	ANE            meetingANEInput
	ReadyLLM       []local.Model
	CorrectionText string
}

func buildSettingsMeetingViewState(translator *i18n.Translator, input settingsMeetingStateInput) settingsMeetingViewState {
	state := settingsMeetingViewState{
		ExcludeVoiceInputs:           input.Meeting.ExcludeVoiceInputs,
		DetectMeetings:               !input.Meeting.NoDetect,
		AutoStart:                    input.Meeting.AutoStart,
		OfferCaptions:                !input.Meeting.NoCaptionOffer,
		HideFromSharing:              input.Meeting.HideFromSharing,
		ASRDisabled:                  len(input.ReadyASR) == 0 || input.ANE.MeetingActive,
		NoLLM:                        len(input.ReadyLLM) == 0,
		CorrectionStyle:              input.CorrectionText,
		CorrectionStyleResetDisabled: input.Meeting.CorrectionStyle == "" && strings.TrimSpace(input.CorrectionText) == strings.TrimSpace(meeting.DefaultCorrectionStyle),
	}
	state.buildMeetingSpeakers(translator, input.Meeting, input.ANE.Status)
	state.buildMeetingSpoken(translator, input.Meeting.Lang, input.SpokenAuto)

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
	state.addNeuralEngine(translator, input.Meeting, input.ANE)
	if input.ANE.MeetingActive {
		state.ASRDisabled, state.ASRNote = true, translator.T("You can change it once the meeting ends")
	}

	state.LLMSelected = translator.T("Automatic")
	state.LLMOptions = append(state.LLMOptions, settingsLanguageViewState{Label: state.LLMSelected})
	for _, model := range input.ReadyLLM {
		state.LLMOptions = append(state.LLMOptions, settingsLanguageViewState{Code: model.ID, Label: model.Name})
	}
	if model, ok := local.Choose(input.ReadyLLM, input.Meeting.LLM); ok {
		state.LLMSelected = model.Name
	}

	return state
}

// The values of Tell speakers apart.
const (
	speakersOff   = "off"
	speakersLive  = "live"
	speakersAfter = "after"
)

// buildMeetingSpeakers fills in Tell speakers apart, and what its model
// needs while it is missing.
func (state *settingsMeetingViewState) buildMeetingSpeakers(translator *i18n.Translator, meeting settings.Meeting, status map[string]models.Status) {
	state.buildMeetingSpeakersOn(runtime.GOOS, translator, meeting, status)
}

// buildMeetingSpeakersOn is buildMeetingSpeakers on goos: Windows cannot
// label speakers as they speak (liveSpeakersOn), so it offers Off and
// After, and settings brought from a Mac that label them live show Off.
func (state *settingsMeetingViewState) buildMeetingSpeakersOn(goos string, translator *i18n.Translator, meeting settings.Meeting, status map[string]models.Status) {
	labels := []string{translator.X("speakers", "Off"), translator.T("As they speak"), translator.T("After")}
	live := liveSpeakersOn(goos)
	state.Speakers = featureSelectViewState{Value: labels[0], Options: []featureOptionViewState{{Label: labels[0], Value: speakersOff}}}
	if live {
		state.Speakers.Options = append(state.Speakers.Options, featureOptionViewState{Label: labels[1], Value: speakersLive})
	}
	state.Speakers.Options = append(state.Speakers.Options, featureOptionViewState{Label: labels[2], Value: speakersAfter})
	note := ""
	switch {
	case meeting.Speakers:
		state.Speakers.Value, note = labels[2], i18n.PlatformFor(translator, "2.1 GB, on this Mac. Chinese or English only", "2.1 GB, on this PC. Chinese or English only")
	case meeting.LiveSpeakers && live:
		state.Speakers.Value, note = labels[1], translator.T("199 MB, on this Mac. Up to eight voices")
	default:
		return
	}
	switch model := status[meetingSpeakerModelID(meeting)]; {
	case model.Installed:
	case model.Downloading:
		state.SpeakerModel = &meetingSpeakerModelViewState{Note: translator.T("Downloading speaker model… %d%%", percent(model.Done, model.Total)), Downloading: true}
	case model.Err != nil:
		state.SpeakerModel = &meetingSpeakerModelViewState{Note: translator.T("The speaker model did not download")}
	default:
		state.SpeakerModel = &meetingSpeakerModelViewState{Note: note}
	}
}

// meetingSpeakerModelID is the model that tells a meeting's speakers apart.
func meetingSpeakerModelID(meeting settings.Meeting) string {
	if meeting.Speakers {
		return models.ASRMoss
	}
	return models.SpeakerDiarization
}

// buildMeetingSpoken fills in Spoken language: the one the user mostly speaks, or one of Voxt's.
func (state *settingsMeetingViewState) buildMeetingSpoken(translator *i18n.Translator, code, auto string) {
	languages := settingsMainLanguageOptions(translator)[1:]
	same := translator.T("Same as you mostly speak")
	if language, ok := lang.Lookup(auto); ok {
		same = translator.T("Same as you mostly speak (%s)", cmp.Or(language.Native, language.NameIn(translator.Locale())))
	}
	state.Spoken = featureSelectViewState{Value: same, Note: translator.T("Pick one when the whole meeting is in it"), Options: []featureOptionViewState{{Label: same}}}
	for _, language := range languages {
		state.Spoken.Options = append(state.Spoken.Options, featureOptionViewState{Label: language.Label, Value: language.Code})
		if language.Code == code {
			state.Spoken.Value = language.Label
		}
	}
}
