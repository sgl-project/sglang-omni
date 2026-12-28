package main

const (
	homeFixSpeechDownload = "download-speech"
	homeFixSpeechModels   = "speech-models"
	homeFixLanguageModels = "language-models"
	homeFixMicrophone     = "microphone"
	homeFixPermissions    = "permissions"
	homeFixTranscribe     = "transcribe"
	homeFixRestartHelper  = "restart-helper"
	homeFixRelaunch       = "relaunch"
)

type homeActions interface {
	// The arrows move by the number of weeks currently visible.
	activityBack(weeks int)
	activityForward(weeks int)
	navigate(path string)
	copyHistoryText(text string)
	openHistoryDetail(id string)
	openMeetingDetail(id string)
	startHomeStep(id string)
	setHomeStatsRange(period string)
	hideHomeNext(id string)
	addHomeShortcut()
	fixHomeReadiness(fix string)
	// openInsightsShare opens the cards to share (insights_deck.go).
	openInsightsShare()
}
