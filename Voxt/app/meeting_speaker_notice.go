package main

import (
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/meeting"
	"github.com/sgl-project/sglang-omni/Voxt/internal/models"
)

// The card's existing high-severity notice chooses one of these actions.
const (
	meetingProblemActionSystemAudio = "system_audio"
	meetingProblemActionDownload    = "download"
	meetingProblemActionSettings    = "settings"
)

func meetingSpeakerModelName() string {
	if model, ok := models.Lookup(models.SpeakerDiarization); ok {
		return model.Name
	}
	return "Speaker model"
}

func meetingSpeakerServiceProblemText(translator *i18n.Translator) string {
	return translator.T("Live speaker labels are unavailable because the speaker model or service could not start. Recording and transcription continue.")
}

// meetingSpeakerProblem explains the live speaker dependency without hiding
// the recording: the same persistent card notice as every recording problem.
func meetingSpeakerProblem(translator *i18n.Translator, status models.Status) *meetingProblemViewState {
	problem := &meetingProblemViewState{
		Key:   meeting.ProblemKeySpeakerStopped,
		Short: translator.T("Speaker labels unavailable"),
	}
	switch {
	case status.Installed:
		problem.Text = meetingSpeakerServiceProblemText(translator)
		problem.Action = translator.T("Open Meeting settings")
		problem.ActionKind = meetingProblemActionSettings
	case status.Downloading:
		problem.Text = translator.T("Live speaker labels are unavailable because %s is still downloading (%d%%). Recording and transcription continue.", meetingSpeakerModelName(), percent(status.Done, status.Total))
		problem.Action = translator.T("Download speaker model")
		problem.ActionKind = meetingProblemActionDownload
	case status.Err != nil:
		problem.Text = translator.T("Live speaker labels are unavailable because %s could not be downloaded. Recording and transcription continue.", meetingSpeakerModelName())
		problem.Action = translator.T("Download speaker model")
		problem.ActionKind = meetingProblemActionDownload
	default:
		problem.Text = translator.T("Live speaker labels are unavailable because %s is not installed. Recording and transcription continue.", meetingSpeakerModelName())
		problem.Action = translator.T("Download speaker model")
		problem.ActionKind = meetingProblemActionDownload
	}
	return problem
}
