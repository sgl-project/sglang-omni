package main

import (
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/meetdetect"
)

// Menu items of the card that offers to record a detected meeting.
const (
	meetingAskAuto       = "auto"
	meetingAskDisable    = "disable"
	meetingAskSettings   = "settings"
	meetingAskNoCaptions = "no-captions"
)

// meetingAskViewState is the card shown when a call is detected, or when
// captions are offered.
type meetingAskViewState struct {
	Visible  bool                     `json:"visible"`
	Title    string                   `json:"title"`
	Detail   string                   `json:"detail"`
	Captions bool                     `json:"captions,omitempty"`
	Start    string                   `json:"start"` // its button
	MenuOpen bool                     `json:"menu_open"`
	Menu     []meetingMoreOptionState `json:"menu"`
}

// buildMeetingAskViewState is the card about app, a meetdetect name ("": no card).
func buildMeetingAskViewState(translator *i18n.Translator, app string, menuOpen bool) meetingAskViewState {
	if app == "" {
		return meetingAskViewState{Menu: []meetingMoreOptionState{}}
	}
	var menu []meetingMoreOptionState
	if !meetdetect.IsChat(app) { // a chat app asks every time
		menu = append(menu, meetingMoreOptionState{ID: meetingAskAuto, Label: translator.T("Record calls without asking")})
	}
	menu = append(menu,
		meetingMoreOptionState{ID: meetingAskDisable, Label: translator.T("Don’t ask again")},
		meetingMoreOptionState{ID: meetingAskSettings, Label: translator.T("Meeting settings…")},
	)
	return meetingAskViewState{
		Visible: true, Start: translator.X("a button", "Record"), Title: translator.T("Record this meeting?"), Detail: translator.T("%s is using your microphone", meetingAppNameFor(translator, app)),
		MenuOpen: menuOpen, Menu: menu,
	}
}

// buildCaptionOfferViewState is the card that offers captions, detail why.
func buildCaptionOfferViewState(translator *i18n.Translator, detail string, menuOpen bool) meetingAskViewState {
	return meetingAskViewState{
		Visible: true, Captions: true, Title: translator.T("Show live captions?"), Detail: detail, Start: translator.T("Show captions"),
		MenuOpen: menuOpen, Menu: []meetingMoreOptionState{
			{ID: meetingAskNoCaptions, Label: translator.T("Don’t offer captions again")},
			{ID: meetingAskSettings, Label: translator.T("Meeting settings…")},
		},
	}
}

// meetingAppNameFor is a meeting app's name as the user knows it.
func meetingAppNameFor(translator *i18n.Translator, app string) string {
	switch app {
	case meetdetect.Zoom:
		return "Zoom"
	case meetdetect.Teams:
		return "Microsoft Teams"
	case meetdetect.Tencent:
		return translator.T("Tencent Meeting")
	case meetdetect.Feishu:
		return translator.T("Lark")
	case meetdetect.DingTalk:
		return translator.T("DingTalk")
	case meetdetect.WeCom:
		return translator.T("WeCom")
	case meetdetect.Slack:
		return "Slack"
	case meetdetect.Discord:
		return "Discord"
	case meetdetect.Webex:
		return "Webex"
	case meetdetect.Meet:
		return "Google Meet"
	}
	return app
}
