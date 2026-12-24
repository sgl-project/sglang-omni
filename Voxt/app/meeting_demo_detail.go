package main

func (host *meetingDemoHost) openMeetingDetail(id string) { host.record("openMeetingDetail %s", id) }
func (host *meetingDemoHost) closeMeetingDetail()         { host.record("closeMeetingDetail") }
func (host *meetingDemoHost) deleteMeeting(id string)     { host.record("deleteMeeting %s", id) }
func (host *meetingDemoHost) meetingReprocess(id string)  { host.record("meetingReprocess %s", id) }
func (host *meetingDemoHost) meetingReprocessSpeech(id string) {
	host.record("meetingReprocessSpeech %s", id)
}
func (host *meetingDemoHost) meetingCorrect(id string) { host.record("meetingCorrect %s", id) }
func (host *meetingDemoHost) meetingFillSpeakers(id string) {
	host.record("meetingFillSpeakers %s", id)
}
func (host *meetingDemoHost) showMeetingInFinder(id string) {
	host.record("showMeetingInFinder %s", id)
}
func (host *meetingDemoHost) regenerateMeetingSummary(id string) {
	host.record("regenerateMeetingSummary %s", id)
}
func (host *meetingDemoHost) openMeetingLanguageModels() { host.record("openMeetingLanguageModels") }
func (host *meetingDemoHost) openMeetingSpeechModels()   { host.record("openMeetingSpeechModels") }
func (host *meetingDemoHost) openMeetingDictionary() {
	host.overlayUI.menu = meetingMenuNone
	host.record("openMeetingDictionary")
}
func (host *meetingDemoHost) copyMeetingTranscript(id string) {
	host.record("copyMeetingTranscript %s", id)
}
func (host *meetingDemoHost) copyMeetingSummary(id string) {
	host.record("copyMeetingSummary %s", id)
}
func (host *meetingDemoHost) toggleMeetingPlayback(id string) {
	host.record("toggleMeetingPlayback %s", id)
}
func (host *meetingDemoHost) seekMeetingPlayback(id string, ms int64) {
	host.record("seekMeetingPlayback %s %d", id, ms)
}
func (host *meetingDemoHost) renameMeetingSpeakers(id string, names map[string]string) {
	host.record("renameMeetingSpeakers %s %v", id, names)
}
func (host *meetingDemoHost) askMeetingFollowUp(id, question string) {
	host.record("askMeetingFollowUp %s %q", id, question)
}
func (host *meetingDemoHost) saveMeetingExport(id string, format meetingExportFormat) {
	host.record("saveMeetingExport %s %s", id, format)
}
