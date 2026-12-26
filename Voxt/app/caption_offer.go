package main

// Captions offered: the user presents (Keynote or PowerPoint fills the
// screen). The card is the one that offers to record a call
// (meeting_ask_view.go), and its button starts Subtitles. A video that plays
// offers nothing: its captions are started by hand.

import (
	"github.com/sgl-project/sglang-omni/Voxt/internal/local"
	"github.com/sgl-project/sglang-omni/Voxt/internal/meeting"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

type captionOfferState struct {
	presenting string // the bundle id of the app that presents, "" for none
	offered    string // the presentation captions were offered for: once each
}

// offersCaptions reports whether captions are offered: wanted, and with the
// two models they need.
func (a *app) offersCaptions() bool {
	f := a.prefs.Features
	return a.meetMgr != nil && !f.Meeting.NoCaptionOffer && !f.IsHidden(settings.HideMeetings) &&
		len(a.installed(local.ASR)) > 0 && len(a.installed(local.LLM)) > 0
}

// syncCaptionOffer offers captions, or takes the card back when the
// presentation is over.
func (a *app) syncCaptionOffer() {
	if a.presenting != a.offered {
		a.offered = ""
	}
	if a.ask.captions != "" && (a.ask.captions != a.presenting || !a.offersCaptions()) {
		a.closeMeetingAsk()
	}
	if a.presenting == "" || a.offered != "" {
		return
	}
	if a.meetingActive() {
		a.offered = a.presenting // Voxt records it already
		return
	}
	if !a.offersCaptions() || a.sess.State.Live() || a.ob.open || a.ask.key != "" {
		return // asked once that is over
	}
	a.offered = a.presenting
	a.ask.captions, a.ask.menu = a.presenting, false
	a.syncMeetingAsk()
}

// startOfferedCaptions starts Subtitles from the card, unfolded.
func (a *app) startOfferedCaptions() {
	a.closeMeetingAsk()
	if a.prefs.Features.Meeting.Collapsed {
		a.setMeetingOverlayCollapsed(false)
	}
	a.startMeetingThen(meeting.ModeCaptions, func(msg string, err error) {
		a.showNotice(sessionNotice{text: msg, action: meetingStartAction(err)})
	})
}

// setCaptionOffer turns the offer of captions on or off.
func (a *app) setCaptionOffer(on bool) {
	a.meetingSettingsSync()
	a.meetingUI.captions = on
	a.updateSettings(func(current *settings.Settings) { current.Features.Meeting.NoCaptionOffer = !on })
	a.syncMicWatch()
	a.syncCaptionOffer()
}
