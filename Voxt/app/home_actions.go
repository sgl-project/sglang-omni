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
	navigate(path string)
	copyHistoryText(text string)
	openMeetingDetail(id string)
	startHomeStep(id string)
	hideHomeNext(id string)
	addHomeShortcut()
	fixHomeReadiness(fix string)
	// openInsightsShare opens the cards to share (insights_picker.go).
	openInsightsShare()
}
