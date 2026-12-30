package main

import (
	"github.com/egoist/mygo"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/meetdetect"
	"github.com/sgl-project/sglang-omni/Voxt/internal/overlay/layout"
)

// meetingAskWindow is the window of the card that offers to record a
// detected meeting, and what it shows.
type meetingAskWindow struct {
	win      *mygo.Window
	shown    bool
	view     meetingAskViewState
	locale   string // the language view was written in
	material mygo.Vibrancy
}

// syncMeetingAsk shows the card as its state says, or hides it. The
// window never takes the front: the user is in the meeting's app.
func (a *app) syncMeetingAsk() {
	a.rebuildMeetingAsk()
	if !a.overlayNative() {
		return
	}
	if !a.ask.view.Visible {
		if a.ask.win != nil && a.ask.shown {
			a.ask.win.Hide()
			a.ask.shown = false
		}
		return
	}
	frame := meetingAskFrame(a.overlayArea(), a.ask.view)
	if a.ask.shown { // it stays on the display it came up on
		frame = meetingAskFrame(mygo.Screen.DisplayMatching(a.ask.win.ContentBounds()).WorkArea, a.ask.view)
	}
	if a.ask.win == nil {
		content := meetingAskContent(
			a.meetingAskViewNow,
			a,
			func() meetingOverlayFaceStyle {
				return meetingOverlayFaceStyle{alpha: sessionCardAlpha(a.prefs.Appearance.CardMaterial, a.prefs.Overlay.Opacity), palette: a.prefs.Appearance.Palette, dark: a.prefs.Overlay.Dark}
			},
		)
		opts := floatingWindowOptions("Voxt meeting detected", frame.Width, frame.Height, content)
		opts.HoverWhileInactive = true // its buttons light up while another app is in front
		opts.Vibrancy = sessionCardVibrancy(a.prefs.Appearance.CardMaterial)
		a.ask.material = opts.Vibrancy
		a.ask.win = mygo.NewWindow(opts)
	}
	material := sessionCardVibrancy(a.prefs.Appearance.CardMaterial)
	if material != a.ask.material {
		a.ask.win.SetVibrancy(material)
		a.ask.material = material
	}
	blur := floatingVibrancyStyle(meetingCardRadius, a.prefs.Overlay.Dark)
	blur.Bottom = float64(frame.Height - layout.Pad - meetingAskFaceH) // the menu draws its own
	a.ask.win.SetContentBounds(frame)
	a.ask.win.SetVibrancyStyle(blur)
	// As the meeting's overlay: a card that names the meeting is not for
	// the people the screen is shared with.
	a.ask.win.SetContentProtection(a.prefs.Features.Meeting.HideFromSharing)
	a.ask.win.Invalidate()
	if !a.ask.shown {
		showFloating(a.ask.win, frame.X, frame.Y)
		a.ask.shown = true
	}
}

// meetingAskViewNow is what the card shows, in the language now: it may
// have changed under the card.
func (a *app) meetingAskViewNow() meetingAskViewState {
	if a.ask.locale != i18n.Locale() {
		a.rebuildMeetingAsk()
	}
	return a.ask.view
}

// rebuildMeetingAsk writes the card's view state in the language now.
func (a *app) rebuildMeetingAsk() {
	a.ask.locale = i18n.Locale()
	translator := i18n.CurrentTranslator()
	if app := a.ask.captions; app != "" {
		a.ask.view = buildCaptionOfferViewState(translator, translator.T("You’re presenting in %s", meetdetect.SlideAppName(app)), a.ask.menu)
		return
	}
	a.ask.view = buildMeetingAskViewState(translator, a.ask.app, a.ask.menu)
}

func (a *app) destroyMeetingAsk() {
	if a.ask.win != nil {
		a.ask.win.Destroy()
		a.ask.win, a.ask.shown = nil, false
		a.ask.material = mygo.VibrancyNone
	}
}
