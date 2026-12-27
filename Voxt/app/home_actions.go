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
	activityBack()
	activityForward()
	navigate(path string)
	copyHistoryText(text string)
	openMeetingDetail(id string)
	startHomeStep(id string)
	setHomeStatsRange(period string)
	hideHomeNext(id string)
	setHomeLink(path string, show, enable bool)
	addHomeShortcut()
	fixHomeReadiness(fix string)
	// openInsightsShare opens the cards to share (insights_deck.go).
	openInsightsShare()
}
