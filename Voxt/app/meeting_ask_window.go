package main

import (
	"github.com/egoist/mygo"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/overlay/layout"
)

// meetingAskWindow is the window of the card that offers to record a
// detected meeting, and what it shows.
type meetingAskWindow struct {
	win    *mygo.Window
	shown  bool
	view   meetingAskViewState
	locale string // the language view was written in
	drag   cardDrag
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
		a.ask.drag = cardDrag{}
		return
	}
	size := meetingAskLayoutModel(a.ask.view)
	if a.ask.win == nil {
		content := meetingAskContent(
			a.meetingAskViewNow,
			a,
			func() meetingOverlayFaceStyle {
				return meetingOverlayFaceStyle{radius: meetingAskRadius, alpha: layout.FaceAlpha(a.prefs.Overlay), palette: a.prefs.Appearance.Palette, dark: a.prefs.Overlay.Dark}
			},
		)
		opts := floatingWindowOptions("Voxt meeting detected", size.Width, size.Height, content)
		opts.HoverWhileInactive = true // the pointer over it shows its close button while another app is in front
		opts.Vibrancy = mygo.VibrancyHUD
		a.ask.win = mygo.NewWindow(opts)
		a.ask.win.SetMovable(true)
	}
	at, area := mygo.Rectangle{}, a.overlayArea()
	place := func(at mygo.Rectangle) mygo.Rectangle { return meetingAskFrame(at, area, size.Width, size.Height) }
	frame := place(at)
	if a.ask.shown {
		area = mygo.Screen.DisplayMatching(a.ask.win.ContentBounds()).WorkArea
		frame, at = a.ask.drag.place(a.ask.win, area, place)
	} else {
		a.ask.drag = cardDrag{frame: frame}
	}
	if frame != at {
		a.ask.win.SetContentBounds(frame)
	}
	a.ask.win.SetVibrancyStyle(floatingVibrancyStyle(meetingAskRadius, a.prefs.Overlay.Dark))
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
	a.ask.view = buildMeetingAskViewState(i18n.CurrentTranslator(), meetingAskInput{App: a.ask.app, Compact: a.ask.compact, MenuOpen: a.ask.menu, End: a.ask.end})
}

func (a *app) destroyMeetingAsk() {
	if a.ask.win != nil {
		a.ask.win.Destroy()
		a.ask.win, a.ask.shown = nil, false
	}
}
