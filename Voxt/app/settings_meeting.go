package main

// Settings → Meetings: its shortcut, whether Voxt offers to record, and
// the models.

import (
	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
)

// meetingSettingsUI is the Meetings page settings controls (not persisted
// in app).
type meetingSettingsUI struct {
	hide       bool
	detect     bool
	auto       bool
	captions   bool
	seen       string
	correction speechContextState
}

// meetingSettings is the Meetings section: its shortcut, how one starts and
// its models. The mode and the translation are chosen on the meeting's card.
func meetingSettings(c *ui.Context, state settingsMeetingViewState, choice modelChoiceViewState, actions interface {
	featureActions
	settingsMeetingActions
}, local *meetingSettingsUI) {
	featureShortcutRows(c, state.Shortcuts, actions)
	settingGroup(c, "", func() {
		title := i18n.T("Hide from screen sharing")
		settingRowNote(c, "mt-hide-share", title, i18n.T("Others don’t see the meeting card when you share your screen. Captions still show while you present"), func() {
			if toggle(c.Key("mt-hide-sw"), &local.hide).Label(title).Changed() {
				actions.setMeetingHideFromSharing(local.hide)
			}
		})
		exclude := state.ExcludeVoiceInputs
		settingRowNote(c, "mt-exclude-voice", i18n.T("Skip personal voice input in summaries"),
			i18n.T("Skip your microphone lines during personal voice input, allowing brief padding on finalized lines. Mixed and unidentified lines stay. Recordings and transcripts stay intact. Turn this off and regenerate to include everything."), func() {
				if toggle(c.Key("mt-exclude-voice-sw"), &exclude).Label(i18n.T("Skip personal voice input in summaries")).Changed() {
					actions.setExcludeVoiceInputs(exclude)
				}
			})

	})
	ui.Column(c).Gap(px(c.Theme(), sp2)).Shrink(0).Children(func() {
		settingGroup(c, i18n.T("When a call starts"), func() {
			title := i18n.T("Offer to record")
			settingRowNote(c, "mt-detect", title, i18n.T("When Zoom, Teams, Meet or another meeting app uses the microphone"), func() {
				if toggle(c.Key("mt-detect-sw"), &local.detect).Label(title).Changed() {
					actions.setMeetingDetect(local.detect)
				}
			})
			if !state.DetectMeetings {
				return
			}
			title = i18n.T("Start without asking")
			settingRowNote(c, "mt-auto", title, i18n.T("Chat apps like Slack ask first, after two minutes"), func() {
				if toggle(c.Key("mt-auto-sw"), &local.auto).Label(title).Changed() {
					actions.setMeetingAutoStart(local.auto)
				}
			})
		})
		if settingsSearchQuery == "" {
			groupNote(c, i18n.T("Get the other person’s consent before you record them"))
		}
	})
	settingGroup(c, i18n.T("Live captions"), func() {
		title := i18n.T("Offer live captions")
		settingRowNote(c, "mt-captions", title, i18n.T("When you present in Keynote or PowerPoint"), func() {
			if toggle(c.Key("mt-captions-sw"), &local.captions).Label(title).Changed() {
				actions.setCaptionOffer(local.captions)
			}
		})
	})
	settingGroup(c, i18n.T("Models"), func() {
		speech := choice.ASR.Value
		title := i18n.T("Speech model")
		settingRowNoteTip(c, "choice-asr", title, i18n.T("Cohere runs on the Neural Engine and tells speakers apart with Nemotron 3. Good on battery"), choice.ASR.Note, func() {
			featureSelect(c, "choice-asr", choice.ASRLabel, &speech, &choice.ASR, actions.setMeetingASR)
		})
		spoken := state.Spoken.Value
		featureModelSelectRow(c, "mt-lang", i18n.T("Spoken language"), i18n.T("Spoken language"), &spoken, &state.Spoken, actions.setMeetingLanguage)
		meetingSpeakers(c, state, actions)
		service := choice.LLM.Value
		featureModelSelectRow(c, "choice-llm", i18n.T("LLM service"), choice.LLMLabel, &service, &choice.LLM, actions.setMeetingLLM)
	})
}

// meetingSpeakers is when a meeting tells speakers apart, and the model
// that takes while it is missing.
func meetingSpeakers(c *ui.Context, state settingsMeetingViewState, actions settingsMeetingActions) {
	title := i18n.T("Tell speakers apart")
	settingRowTip(c, "mt-speakers", title, i18n.Platform("After the meeting is more accurate, and the summary comes about a minute later. Both run on this Mac", "After the meeting is more accurate, and the summary comes about a minute later. Both run on this PC"), func() {
		options, selected := make([]string, len(state.Speakers.Options)), 0
		for i, option := range state.Speakers.Options {
			options[i] = option.Label
			if option.Label == state.Speakers.Value {
				selected = i
			}
		}
		if segmented(c.Key("mt-speakers-sel"), &selected, options...).Label(title).Changed() {
			actions.setMeetingSpeakers(state.Speakers.Options[selected].Value)
		}
	})
	model := state.SpeakerModel
	if model == nil {
		return
	}
	settingRowNote(c, "mt-speaker-model", i18n.T("Speaker model"), model.Note, func() {
		if !model.Downloading && primaryButton(c.Key("mt-speaker-get"), i18n.T("Download")).Clicked() {
			actions.downloadMeetingSpeakerModel()
		}
	})
}
