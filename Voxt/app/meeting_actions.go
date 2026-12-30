package main

type meetingExportFormat string

const (
	meetingExportText     meetingExportFormat = "txt"
	meetingExportMarkdown meetingExportFormat = "md"
	// meetingExportSummary: the summary and its to-dos, as Markdown.
	meetingExportSummary meetingExportFormat = "summary"
)

type meetingsActions interface {
	keyActions
	navigate(path string)
	startMeeting()
	requestMeetingFinish()
	keepMeetingRecording()
	loadMeetings()
	searchMeetings(query string)
	showMeetingsPage(page int)
	openMeetingDetail(id string)
	deleteMeeting(id string)
	meetingReprocess(id string)
	continueMeeting(id string)
	meetingReprocessSpeech(id string)
	meetingFillSpeakers(id string)
	meetingCorrect(id string)
	showMeetingInFinder(id string)
	regenerateMeetingSummary(id string)
	askMeetingFollowUp(id, question string)
	openMeetingLanguageModels()
	openMeetingSpeechModels()
	openMeetingDictionary()
	copyMeetingTranscript(id string)
	copyMeetingSummary(id string)
	saveMeetingExport(id string, format meetingExportFormat)
	toggleMeetingPlayback(id string)
	seekMeetingPlayback(id string, startMS int64)
	renameMeetingSpeakers(id string, names map[string]string)
	copyHistoryText(text string)
	setNextMeetingContext(text string)
	setMeetingContext(id, text string)
}

type meetingOverlayActions interface {
	meetingPauseResume()
	requestMeetingFinish()
	meetingSetModeID(id string)
	meetingSetTargetID(languageCode string) // "": not translated
	toggleMeetingMenu(menu meetingMenu)
	chooseMeetingMore(id string)
	setMeetingOverlayCollapsed(collapsed bool)
	meetingCardPointer(over bool)
	answerMeetingCard(question string, yes bool)
	allowMeetingSystemAudio()
	downloadMeetingSpeakerModel()
	openMeetingSpeechModels()
	openSavedMeeting()
	continueUnfinishedMeeting()
	keepMeetingRecording()
	resizeMeetingCard(edges uint8, dx, dy float32)
	endMeetingResize()
}

// meetingOverlayAfterFrame runs the overlay's actions after the frame that
// handled the click. A click is handled while the view builds, and an
// action that resized the window then (a menu, a question) had that frame,
// drawn for the old size, stretched over the new one: the card flashed.
// After it, the resize draws the new size at once.
type meetingOverlayAfterFrame struct{ a *app }

func (o meetingOverlayAfterFrame) meetingPauseResume()   { o.a.post(o.a.meetingPauseResume) }
func (o meetingOverlayAfterFrame) requestMeetingFinish() { o.a.post(o.a.requestMeetingFinish) }
func (o meetingOverlayAfterFrame) meetingSetModeID(id string) {
	o.a.post(func() { o.a.meetingSetModeID(id) })
}
func (o meetingOverlayAfterFrame) meetingSetTargetID(code string) {
	o.a.post(func() { o.a.meetingSetTargetID(code) })
}
func (o meetingOverlayAfterFrame) toggleMeetingMenu(menu meetingMenu) {
	o.a.post(func() { o.a.toggleMeetingMenu(menu) })
}
func (o meetingOverlayAfterFrame) chooseMeetingMore(id string) {
	o.a.post(func() { o.a.chooseMeetingMore(id) })
}
func (o meetingOverlayAfterFrame) setMeetingOverlayCollapsed(collapsed bool) {
	o.a.post(func() { o.a.setMeetingOverlayCollapsed(collapsed) })
}
func (o meetingOverlayAfterFrame) meetingCardPointer(over bool) {
	o.a.post(func() { o.a.meetingCardPointer(over) })
}
func (o meetingOverlayAfterFrame) answerMeetingCard(question string, yes bool) {
	o.a.post(func() { o.a.answerMeetingCard(question, yes) })
}
func (o meetingOverlayAfterFrame) allowMeetingSystemAudio() { o.a.post(o.a.allowMeetingSystemAudio) }
func (o meetingOverlayAfterFrame) downloadMeetingSpeakerModel() {
	o.a.post(o.a.downloadMeetingSpeakerModel)
}
func (o meetingOverlayAfterFrame) openMeetingSpeechModels() { o.a.post(o.a.openMeetingSpeechModels) }
func (o meetingOverlayAfterFrame) openSavedMeeting()        { o.a.post(o.a.openSavedMeeting) }
func (o meetingOverlayAfterFrame) continueUnfinishedMeeting() {
	o.a.post(o.a.continueUnfinishedMeeting)
}
func (o meetingOverlayAfterFrame) keepMeetingRecording() { o.a.post(o.a.keepMeetingRecording) }
func (o meetingOverlayAfterFrame) resizeMeetingCard(edges uint8, dx, dy float32) {
	o.a.post(func() { o.a.resizeMeetingCard(edges, dx, dy) })
}
func (o meetingOverlayAfterFrame) endMeetingResize() { o.a.post(o.a.endMeetingResize) }
