package main

import "github.com/sgl-project/sglang-omni/Voxt/internal/i18n"

// The demo's side of the meeting card: its questions open and close as in
// the app, and every action is recorded.

func (host *meetingDemoHost) requestMeetingFinish() {
	host.overlayUI.menu = meetingMenuNone
	host.record("requestMeetingFinish")
}

func (host *meetingDemoHost) answerMeetingCard(question string, yes bool) {
	host.overlayUI.question = ""
	host.record("answerMeetingCard %s %t", question, yes)
}

func (host *meetingDemoHost) chooseMeetingMore(id string) {
	host.overlayUI.menu = meetingMenuNone
	switch id {
	case "discard":
		host.overlayUI.question = meetingAskDiscard
	}
	host.record("chooseMeetingMore %s", id)
}

func (host *meetingDemoHost) pickMeetingIntro(mode string) { host.record("pickMeetingIntro %s", mode) }
func (host *meetingDemoHost) closeMeetingIntro()           { host.record("closeMeetingIntro") }

func (host *meetingDemoHost) allowMeetingSystemAudio() { host.record("allowMeetingSystemAudio") }
func (host *meetingDemoHost) openSavedMeeting()        { host.record("openSavedMeeting") }
func (host *meetingDemoHost) keepMeetingRecording()    { host.record("keepMeetingRecording") }

// overlayState is the fixture's card with what the controls changed since.
func (host *meetingDemoHost) overlayState(state meetingOverlayViewState) meetingOverlayViewState {
	if folded := host.overlayCollapsed; folded != state.Collapsed {
		state.Collapsed, state.Shape = folded, meetingShapeChat
		if folded {
			state.Shape = meetingShapePill
		}
	}
	if host.overlayUI.question != "" {
		state.Shape = meetingShapeChat
		state.Question = meetingCardQuestion(i18n.CurrentTranslator(), host.overlayUI.question)
	}
	return state
}

// meetingChoice is the fixture's model menus.
func (host *meetingDemoHost) meetingChoice() modelChoiceViewState {
	return meetingModelChoice(*host.current().state.MeetingSettings)
}
