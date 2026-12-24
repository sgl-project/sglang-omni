package main

// Meeting settings on the Meetings page (/meetings): capture mode,
// screen-sharing privacy for the overlay, the speech model and its language,
// the language model, and consent text.

import (
	"slices"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
)

// meetingSettingsUI is the Meetings page settings controls (not persisted
// in app; mode is read from settings each frame).
type meetingSettingsUI struct {
	mode       string
	hide       bool
	detect     bool
	auto       bool
	seen       string
	correction speechContextState
}

func meetingCaptureSettings(c *ui.Context, state settingsMeetingViewState, actions settingsMeetingActions, local *meetingSettingsUI) {
	captureMode := state.CaptureModeSelected
	settingRow(c, "mt-mode-row", i18n.T("Capture mode"), "", func() {
		if ui.Select(c.Key("mt-mode"), &captureMode, settingsLanguageLabels(state.CaptureModeOptions)).Label(i18n.T("Capture mode")).Changed() {
			actions.setMeetingCaptureMode(settingsLanguageCode(captureMode, state.CaptureModeOptions))
		}
	})
	settingRow(c, "mt-detect", i18n.T("Detect meetings"),
		i18n.T("When a meeting app starts using the microphone, Voxt offers to record it."), func() {
			if ui.Switch(c.Key("mt-detect-sw"), &local.detect).Label(i18n.T("Detect meetings")).Changed() {
				actions.setMeetingDetect(local.detect)
			}
		})
	if state.DetectMeetings {
		settingRow(c, "mt-auto", i18n.T("Start recording automatically"),
			i18n.T("A detected meeting is recorded without asking. Chat apps that also record voice messages still ask."), func() {
				if ui.Switch(c.Key("mt-auto-sw"), &local.auto).Label(i18n.T("Start recording automatically")).Changed() {
					actions.setMeetingAutoStart(local.auto)
				}
			})
	}
	settingRow(c, "mt-hide-share", i18n.T("Hide from screen sharing"),
		"", func() {
			if ui.Switch(c.Key("mt-hide-sw"), &local.hide).Label(i18n.T("Hide meeting overlay")).Changed() {
				actions.setMeetingHideFromSharing(local.hide)
			}
		})
}

func meetingLiveSpeakerSettings(c *ui.Context, state settingsMeetingViewState, actions settingsMeetingActions) {
	t := c.Theme()
	liveSpeakers := state.LiveSpeakers
	settingRow(c, "mt-live-speakers", i18n.T("Live speaker labels"), i18n.T("Distinguish up to eight remote voices from audio."), func() {
		if !state.SpeakerReady {
			if state.SpeakerDownloading {
				ui.Text(c, i18n.T("Downloading speaker model… %d%%", state.SpeakerProgress)).FontSize(px(t, fsCaption)).TextColor(t.TextMuted)
				return
			}
			label := i18n.T("Download and enable (199 MB)")
			if state.SpeakerOnDisk {
				label = i18n.T("Use existing model and enable")
			} else if state.SpeakerFailed {
				label = i18n.T("Retry download and enable")
			}
			if ghostButton(c.Key("mt-speaker-download"), label).Clicked() {
				actions.setMeetingLiveSpeakers(true)
			}
			return
		}
		if ui.Switch(c.Key("mt-live-speakers-sw"), &liveSpeakers).Label(i18n.T("Live speaker labels")).Changed() {
			actions.setMeetingLiveSpeakers(liveSpeakers)
		}
	})
}

// meetingASRSettings are the meeting's speech model (the menu Transcribe
// has, Automatic first) and the language it listens for.
func meetingASRSettings(c *ui.Context, state settingsMeetingViewState, actions settingsMeetingActions) {
	t := c.Theme()
	speechModel := state.ASRSelected
	settingRow(c, "mt-asr", i18n.T("Speech recognition"), "", func() {
		if ui.Select(c.Key("mt-asr-sel"), &speechModel, settingsLanguageLabels(state.ASROptions)).Label(i18n.T("Speech model for meetings")).Width(px(t, 260)).Shrink(1).MinWidth(px(t, 160)).
			Disabled(state.ASRDisabled).Changed() {
			actions.setMeetingASR(settingsLanguageCode(speechModel, state.ASROptions))
		}
	})
	spokenLanguage := state.SpokenLanguageSelected
	settingRow(c, "mt-lang", i18n.T("Spoken language"), i18n.T("The language the speech model listens for. Choose one when the whole meeting is in it."), func() {
		if ui.Select(c.Key("mt-lang-sel"), &spokenLanguage, settingsLanguageLabels(state.SpokenLanguageOptions)).Label(i18n.T("Spoken language in meetings")).Width(px(t, 260)).Shrink(1).MinWidth(px(t, 160)).Changed() {
			actions.setMeetingLanguage(settingsLanguageCode(spokenLanguage, state.SpokenLanguageOptions))
		}
	})
	speakers, note := state.Speakers.Value, ""
	if chosen := chosenOption(state.Speakers); chosen != nil {
		note = chosen.Note
	}
	settingRowNoteTip(c, "mt-speakers", i18n.T("Speaker labels"),
		i18n.T("Measured on one 52-minute meeting with a remote language model. A slower service adds 10–30 s to every choice."), note, func() {
			options := make([]string, len(state.Speakers.Options))
			for i, option := range state.Speakers.Options {
				options[i] = option.Label
			}
			if ui.Select(c.Key("mt-speakers-sel"), &speakers, options).Label(i18n.T("Speaker labels in meetings")).Width(px(t, 260)).Shrink(1).MinWidth(px(t, 160)).Changed() {
				actions.setMeetingSpeakers(speakers == state.Speakers.Options[1].Label)
			}
		})
	strategyPicture(c, "mt-speakers", i18n.T("While it records"), i18n.T("After it ends: you wait"), state.Speakers, meetingSpeakerBlocks, "")
	enabled := state.VoiceMatching
	settingRowNote(c, "mt-voice-matching", i18n.T("Match voiceprints after meetings"),
		i18n.T("Optional for MOSS speaker labels. Uses a local CAM++ model to match remote voices within one meeting. Turns off when you quit Voxt."), func() {
			if ui.Switch(c.Key("mt-voice-matching-sw"), &enabled).Label(i18n.T("Match voiceprints after meetings")).Changed() {
				actions.setVoiceMatching(enabled)
			}
		})
}

// meetingSpeakerBlocks draws each speaker-label choice: the lines
// corrected while it records, then what is left after it ends (light:
// the system audio recognised; dark: correction and the summary), the
// waits about 20 s and 85 s apart.
var meetingSpeakerBlocks = map[string][]strategyBlock{
	"off": {{from: 0.08, size: 0.06}, {from: 0.28, size: 0.06}, {from: 0.48, size: 0.06}, {from: 0.68, size: 0.06},
		{from: 0.88, size: 0.06}, {after: true, from: 0.02, size: 0.12}},
	"on": {{from: 0.08, size: 0.04}, {from: 0.28, size: 0.04}, {from: 0.48, size: 0.04}, {from: 0.68, size: 0.04},
		{from: 0.88, size: 0.04}, {after: true, from: 0.02, size: 0.36, light: true}, {after: true, from: 0.4, size: 0.12}},
}

func meetingLLMSettings(c *ui.Context, state settingsMeetingViewState, actions settingsMeetingActions) {
	t := c.Theme()
	languageModel := state.LLMSelected
	settingRow(c, "mt-llm", i18n.T("Language model for meetings"),
		i18n.T("Summaries, live translation and follow-up questions send the full meeting text to this model."), func() {
			if ui.Select(c.Key("mt-llm-sel"), &languageModel, settingsLanguageLabels(state.LLMOptions)).Label(i18n.T("Language model")).Changed() {
				actions.setMeetingLLM(settingsLanguageCode(languageModel, state.LLMOptions))
			}
			if state.NoLLM {
				ui.Text(c, i18n.T("No language model is set up, so summaries and translation are off.")).
					FontSize(px(t, fsCaption)).TextColor(t.TextMuted)
			}
		})
	exclude := state.ExcludeVoiceInputs
	settingRowNote(c, "mt-exclude-voice", i18n.T("Skip personal voice input in summaries"),
		i18n.T("Skip your microphone lines during personal voice input, allowing brief padding on finalized lines. Mixed and unidentified lines stay. Recordings and transcripts stay intact. Turn this off and regenerate to include everything."), func() {
			if ui.Switch(c.Key("mt-exclude-voice-sw"), &exclude).Label(i18n.T("Skip personal voice input in summaries")).Changed() {
				actions.setExcludeVoiceInputs(exclude)
			}
		})
	target := state.TranslateSelected
	settingRow(c, "mt-translate", i18n.T("Live translation"),
		i18n.T("The language live translation (the meeting window's ⋯ menu) writes in. Automatic follows Translate."), func() {
			if ui.Select(c.Key("mt-translate-sel"), &target, settingsLanguageLabels(state.TranslateOptions)).Label(i18n.T("Translate into")).Width(px(t, 260)).Shrink(1).MinWidth(px(t, 160)).Changed() {
				actions.setMeetingTranslateTarget(settingsLanguageCode(target, state.TranslateOptions))
			}
		})
	limits := []int{3, 5, 8} // 0 (unset) is 3
	var labels []string
	for _, seconds := range limits {
		labels = append(labels, i18n.T("Up to %d seconds", seconds))
	}
	selected := labels[max(0, slices.Index(limits, state.PresentationSeconds))]
	settingRow(c, "mt-present", i18n.T("Presentation captions"),
		i18n.T("Subtitles show each phrase edited and translated by the meeting language model, each at most about this long."), func() {
			if ui.Select(c.Key("mt-present-limit"), &selected, labels).Label(i18n.T("Presentation captions")).Changed() {
				actions.setMeetingPresentation(limits[slices.Index(labels, selected)])
			}
		})
}

func meetingCorrectionStyleSettings(c *ui.Context, state settingsMeetingViewState, actions settingsMeetingActions, local *meetingSettingsUI) {
	t := c.Theme()
	sectionTitle(c, i18n.T("Transcript correction"))
	caption(c, i18n.T("Choose how the language model corrects the transcript. It still keeps every line and uses your dictionary and Speech context."))
	input := ui.TextArea(c.Key("mt-correction-style"), &local.correction.text).Label(i18n.T("Correction style for meeting transcripts")).
		Placeholder(i18n.T("For example: keep the conversation's original tone; use concise sentences; keep English product names in English.")).MinHeight(px(t, 96))
	actions.autosaveMeetingCorrectionStyle(input.Changed(), input.Focused())
	if ghostButton(c.Key("mt-correction-reset"), i18n.T("Reset to default prompt")).Disabled(state.CorrectionStyleResetDisabled).Clicked() {
		actions.resetMeetingCorrectionStyle()
	}
}

func meetingConsent(c *ui.Context) {
	t := c.Theme()
	ui.Text(c, i18n.T("Get the other person's consent before you record them speaking.")).
		FontSize(px(t, fsCaption)).TextColor(t.TextMuted)
}
