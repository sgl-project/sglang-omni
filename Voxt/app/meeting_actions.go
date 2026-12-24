package main

type meetingExportFormat string

const (
	meetingExportText     meetingExportFormat = "txt"
	meetingExportMarkdown meetingExportFormat = "md"
	// meetingExportSummary: the summary and its to-dos, as Markdown.
	meetingExportSummary meetingExportFormat = "summary"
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
	// autosaveNextMeetingContext and autosaveMeetingContext follow the two
	// context fields: the next meeting's (settings) and the meeting id's.
	autosaveNextMeetingContext(changed, focused bool)
	autosaveMeetingContext(id string, changed, focused bool)
}

type meetingOverlayActions interface {
	meetingPauseResume()
	meetingFinish()
	meetingSave()
	meetingDiscard()
	meetingSetModeID(id string)
	meetingSetTargetID(languageCode string)
	copyLiveMeetingTranscript()
	openMeetingDictionary()
	toggleMeetingMenu(menu meetingMenu)
	// hoverMeetingCaptions: the pointer entered or left the caption band
	// (meetingOverlayLocalUI.captionHover).
	hoverMeetingCaptions()
	setMeetingOverlayCollapsed(collapsed bool)
	// resizeMeetingCard follows a press on the card's edges, and
	// endMeetingCardResize saves the size when it lets go (card.go).
	resizeMeetingCard(edges uint8, dx, dy float32)
	endMeetingCardResize()
	requestMeetingDiscard()
	requestMeetingFinish()
	keepMeetingRecording()
}

// meetingOverlayAfterFrame runs the overlay's actions after the frame that
// handled the click. A click is handled while the view builds, and an
// action that resized the window then (expand, collapse, End's bubble, a
// menu) had that frame, drawn for the old size, stretched over the new one:
// the card flashed. After it, the resize draws the new size at once.
type meetingOverlayAfterFrame struct{ a *app }

func (o meetingOverlayAfterFrame) meetingPauseResume() { o.a.post(o.a.meetingPauseResume) }
func (o meetingOverlayAfterFrame) meetingFinish()      { o.a.post(o.a.meetingFinish) }
func (o meetingOverlayAfterFrame) meetingSave()        { o.a.post(o.a.meetingSave) }
func (o meetingOverlayAfterFrame) meetingDiscard()     { o.a.post(o.a.meetingDiscard) }
func (o meetingOverlayAfterFrame) meetingSetModeID(id string) {
	o.a.post(func() { o.a.meetingSetModeID(id) })
}
func (o meetingOverlayAfterFrame) meetingSetTargetID(code string) {
	o.a.post(func() { o.a.meetingSetTargetID(code) })
}
func (o meetingOverlayAfterFrame) copyLiveMeetingTranscript() {
	o.a.post(o.a.copyLiveMeetingTranscript)
}
func (o meetingOverlayAfterFrame) openMeetingDictionary() { o.a.post(o.a.openMeetingDictionary) }
func (o meetingOverlayAfterFrame) hoverMeetingCaptions()  { o.a.post(o.a.hoverMeetingCaptions) }
func (o meetingOverlayAfterFrame) toggleMeetingMenu(menu meetingMenu) {
	o.a.post(func() { o.a.toggleMeetingMenu(menu) })
}
func (o meetingOverlayAfterFrame) setMeetingOverlayCollapsed(collapsed bool) {
	o.a.post(func() { o.a.setMeetingOverlayCollapsed(collapsed) })
}
func (o meetingOverlayAfterFrame) resizeMeetingCard(edges uint8, dx, dy float32) {
	o.a.post(func() { o.a.resizeMeetingCard(edges, dx, dy) })
}
func (o meetingOverlayAfterFrame) endMeetingCardResize()  { o.a.post(o.a.endMeetingCardResize) }
func (o meetingOverlayAfterFrame) requestMeetingDiscard() { o.a.post(o.a.requestMeetingDiscard) }
func (o meetingOverlayAfterFrame) requestMeetingFinish()  { o.a.post(o.a.requestMeetingFinish) }
func (o meetingOverlayAfterFrame) keepMeetingRecording()  { o.a.post(o.a.keepMeetingRecording) }
