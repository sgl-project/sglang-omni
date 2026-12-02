package main

type meetingExportFormat string

const (
	meetingExportText     meetingExportFormat = "txt"
	meetingExportMarkdown meetingExportFormat = "md"
)

type meetingsActions interface {
	startMeeting()
	meetingFinish()
	loadMeetings()
	searchMeetings(query string)
	showMeetingsPage(page int)
	openMeetingDetail(id string)
	closeMeetingDetail()
	deleteMeeting(id string)
	meetingReprocess(id string)
	meetingCorrect(id string)
	showMeetingInFinder(id string)
	regenerateMeetingSummary(id string)
	askMeetingFollowUp(id, question string)
	openMeetingLanguageModels()
	openMeetingSpeechModels()
	copyMeetingTranscript(id string)
	saveMeetingExport(id string, format meetingExportFormat)
	toggleMeetingPlayback(id string)
	seekMeetingPlayback(id string, startMS int64)
	renameMeetingSpeakers(id string, names map[string]string)
}

type meetingOverlayActions interface {
	meetingPauseResume()
	meetingFinish()
	meetingSave()
	meetingDiscard()
	meetingSetModeID(id string)
	toggleMeetingTranslation(id string)
	copyLiveMeetingTranscript()
	toggleMeetingMenu(menu meetingMenu)
	setMeetingOverlayCollapsed(collapsed bool)
	// resizeMeetingCard follows a press on the card's edges, and
	// endMeetingCardResize saves the size when it lets go (card.go).
	resizeMeetingCard(edges uint8, dx, dy float32)
	endMeetingCardResize()
	requestMeetingDiscard()
}
