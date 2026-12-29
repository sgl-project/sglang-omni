package main

// The demo's side of the card that offers to record a detected meeting:
// the fixture seeds its menu, and the controls change
// it as the app's controller would.

type meetingAskDemoUI struct {
	menu bool
}

func (host *meetingDemoHost) startDetectedMeeting() { host.record("startDetectedMeeting") }
func (host *meetingDemoHost) dismissMeetingAsk()    { host.record("dismissMeetingAsk") }

func (host *meetingDemoHost) toggleMeetingAskMenu() {
	host.askUI.menu = !host.askUI.menu
	host.record("toggleMeetingAskMenu")
}

func (host *meetingDemoHost) chooseMeetingAskMenu(id string) {
	host.askUI.menu = false
	host.record("chooseMeetingAskMenu %s", id)
}
