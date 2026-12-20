package main

import (
	"github.com/egoist/mygo"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/meeting"
	"github.com/sgl-project/sglang-omni/Voxt/internal/overlay/layout"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

type meetingOverlayState struct {
	meetOvWin        *mygo.Window
	meetOvShown      bool
	meetOvView       meetingOverlayViewState
	meetOvModel      meetingOverlayModel
	meetOvTranslator *i18n.Translator
	meetOvLocale     string
	meetOvUI         meetingOverlayLocalUI
	// meetOvPending is the state Pause or Resume asked for, shown at once
	// ("": none): a pause waits for the tracks' last words, which took
	// seconds on a busy Mac while the button seemed not to answer.
	meetOvPending meeting.State
	// meetOvEndOpen: the window has End's bubble in it (meetingOverlayEndFrame).
	meetOvEndOpen bool
	meetOvResize  cardResize
	meetOvDrag    cardDrag
}

// meetingContentProtectionHook is set in tests to observe SetContentProtection.
var meetingContentProtectionHook func(bool)

const meetingCardSize = "meeting"

func (a *app) meetingOverlayCollapsed() bool {
	return a.meetOvUI.collapsed || !a.meetSnap.Presenting && a.prefs.Features.Meeting.Collapsed
}

func (a *app) rebuildMeetingOverlay() {
	if a.meetOvTranslator == nil || a.meetOvLocale != i18n.Locale() {
		a.meetOvTranslator = i18n.NewTranslator(i18n.Locale())
		a.meetOvLocale = i18n.Locale()
	}
	snap := a.meetSnap
	if p := a.meetOvPending; p != "" && (snap.State == meeting.StateRecording || snap.State == meeting.StatePaused) {
		snap.State = p // the press shows before the tracks have stopped or started
	}
	a.meetOvView = buildMeetingOverlayViewState(a.meetOvTranslator, snap, a.meetingOverlayCollapsed(), a.prefs.Features.CardSize(meetingCardSize))
	card := meetingCardWindow{a}
	frame := a.prefs.Features.CardFrames[card.sizeKey()]
	if snap.Presenting && frame.W == 0 {
		frame = settings.CardFrame{W: captionDefaultW, H: 1} // the height follows the captions
	}
	if frame.W > 0 && frame.H > 0 {
		minW, minH := card.minFace()
		frame.W, frame.H = fitFace(frame, minW, minH, a.meetingOverlayArea(), a.prefs.Overlay.Margin)
		a.meetOvView.Frame = frame
	} else {
		a.meetOvView.Frame = settings.CardFrame{}
	}
	a.meetOvView.CaptionHover = snap.Presenting && a.meetOvUI.captionHover
	a.meetOvView.CaptionFont = settings.ResolveFont(a.prefs.Appearance.Font)
	if a.meetOvResize.edges != 0 {
		a.meetOvView.Frame = a.meetOvResize.frame
	}
	menu := a.meetOvUI.menu
	if a.meetOvUI.endAsk {
		menu = meetingMenuEnd // End's bubble: the window makes room for it
	}
	a.meetOvModel = meetingOverlayLayoutModel(a.meetOvView, menu)
	if a.meetOvUI.abandon && a.meetOvModel.Captions { // the band is shorter than Cancel's dialog
		a.meetOvModel.Layout.Height = max(a.meetOvModel.Layout.Height, captionAbandonH)
	}
}

func (a *app) meetingOverlayStyle(model meetingOverlayModel) meetingOverlayFaceStyle {
	mode, faceHeight := meetingOverlayFace(model)
	return meetingOverlayFaceStyle{
		radius:  faceRadius(a.prefs.Overlay, mode, faceHeight),
		alpha:   layout.FaceAlpha(a.prefs.Overlay),
		palette: a.prefs.Appearance.Palette,
		font:    settings.ResolveFont(a.prefs.Appearance.Font),
		dark:    a.prefs.Overlay.Dark,
	}
}

func (a *app) meetingOverlayModel() meetingOverlayModel {
	a.rebuildMeetingOverlay()
	return a.meetOvModel
}

func (a *app) syncMeetingOverlay() {
	model := a.meetingOverlayModel()
	if !a.overlayNative() {
		return
	}
	show := a.meetingActive() || a.meetSnap.State == meeting.StateFinishing
	if !show {
		if a.meetOvWin != nil && a.meetOvShown {
			a.meetOvWin.Hide()
			a.meetOvShown = false
		}
		a.meetOvDrag = cardDrag{}
		a.meetOvResize = cardResize{} // a resize the card's end cut short
		return
	}
	width, height := model.Layout.Width, model.Layout.Height
	if a.meetOvWin == nil {
		content := meetingOverlayContent(
			func() meetingOverlayViewState { return a.meetOvView },
			func() meetingOverlayModel { return a.meetOvModel },
			meetingOverlayAfterFrame{a},
			&a.meetOvUI,
			func() meetingOverlayAnimation {
				return meetingOverlayAnimation{motion: a.overlayMotion(), phase: a.overlayPhase()}
			},
			func() meetingOverlayFaceStyle { return a.meetingOverlayStyle(a.meetOvModel) },
		)
		opts := cardWindowOptions("Voxt meeting", width, height, content)
		opts.Vibrancy = mygo.VibrancyHUD
		opts.StateKey = "meeting-overlay"
		a.meetOvWin = mygo.NewWindow(opts)
		a.meetOvWin.SetMovable(true)
	}
	area := a.meetingOverlayArea()
	// End's bubble opens above the face, over End, the face where it was.
	below := a.meetOvUI.endBelow
	place := func(at mygo.Rectangle) (frame mygo.Rectangle) {
		frame, below = meetingOverlayEndFrame(at, area, width, height, model.EndAsk, a.meetOvEndOpen, a.meetOvUI.endBelow)
		return frame
	}
	at, frame := mygo.Rectangle{}, place(mygo.Rectangle{})
	if a.meetOvShown {
		frame, at = a.meetOvDrag.place(a.meetOvWin, area, place)
	} else {
		a.meetOvDrag = cardDrag{frame: frame}
	}
	a.meetOvUI.endBelow, a.meetOvEndOpen = below, model.EndAsk
	if a.meetOvResize.edges != 0 {
		frame = a.meetOvResize.resizedFrame(frame) // on the screen once let go
		a.meetOvDrag.frame = frame                 // a resize moves the window, no drag
	}
	x, y := frame.X, frame.Y
	mode, faceHeight := meetingOverlayFace(model)
	top, bottom := float64(layout.Pad), float64(layout.Pad)
	if model.EndAsk { // the blur is the face's; the bubble draws its own
		if a.meetOvUI.endBelow {
			bottom += meetingOvEndAskH
		} else {
			top += meetingOvEndAskH
		}
	}
	blur := mygo.VibrancyStyle{Top: top, Right: layout.Pad, Bottom: bottom, Left: layout.Pad,
		Radius: float64(faceRadius(a.prefs.Overlay, mode, faceHeight)), Dark: a.prefs.Overlay.Dark, Light: !a.prefs.Overlay.Dark}
	if frame != at {
		// The resize draws the new frame at once: the blur's corners are
		// the new ones by then, and its insets fit the new size after.
		a.meetOvWin.SetVibrancyStyle(blur)
		a.meetOvWin.SetContentBounds(frame)
	}
	a.meetOvWin.SetVibrancyStyle(blur)
	a.meetOvWin.Invalidate()
	if rows := a.meetOvView.Rows; a.meetSnap.Presenting && len(rows) > 0 && a.meetMgr != nil {
		a.meetMgr.NoteRendered(rows[len(rows)-1].Key)
	}
	a.applyMeetingOverlayProtection()
	if !a.meetOvShown {
		showFloating(a.meetOvWin, x, y)
		a.meetOvShown = true
	}
}

// Native window code applies the frame computed by the view.
func (a *app) applyMeetingOverlayProtection() {
	hide := a.prefs.Features.Meeting.HideFromSharing
	if meetingContentProtectionHook != nil {
		meetingContentProtectionHook(hide)
	}
	if a.meetOvWin != nil {
		a.meetOvWin.SetContentProtection(hide)
	}
}

func (a *app) hoverMeetingCaptions() { a.syncMeetingOverlay() }

func (a *app) toggleMeetingMenu(menu meetingMenu) {
	if a.meetOvUI.menu == menu {
		menu = meetingMenuNone
	}
	a.meetOvUI.menu = menu
	a.syncMeetingOverlay()
}

func (a *app) setMeetingOverlayCollapsed(collapsed bool) {
	a.meetOvUI.collapsed, a.meetOvUI.menu = collapsed, meetingMenuNone
	if !a.meetSnap.Presenting {
		a.updateSettings(func(state *settings.Settings) { state.Features.Meeting.Collapsed = collapsed })
	}
	a.syncMeetingOverlay()
}

// meetingOverlayArea is the work area of the display the meeting card is
// on, or the overlay's before it shows.
func (a *app) meetingOverlayArea() mygo.Rectangle {
	if a.meetOvWin != nil && a.meetOvShown {
		return mygo.Screen.DisplayMatching(a.meetOvWin.ContentBounds()).WorkArea
	}
	return a.overlayArea()
}

// The meeting card as a card (card.go).
type meetingCardWindow struct{ *app }

func (c meetingCardWindow) resizing() *cardResize { return &c.meetOvResize }
func (c meetingCardWindow) face() (mygo.Rectangle, int, int) {
	model := c.meetingOverlayModel()
	l := model.Layout
	window := mygo.Rectangle{Width: l.Width, Height: l.Height}
	if c.meetOvWin != nil && c.meetOvShown {
		window = c.meetOvWin.ContentBounds()
	}
	_, height := meetingOverlayFace(model)
	// The band's own height: the hover bar comes and goes over it.
	return window, l.Width - 2*layout.Pad, height - captionHoverH(c.meetOvView)
}
func (c meetingCardWindow) minFace() (int, int) {
	if c.meetSnap.Presenting { // a band of one line
		// Expanded, the hover bar is the card's head: as narrow as the card.
		width := captionCompactW
		if !c.meetOvUI.collapsed {
			width = meetingOvWidths[0]
		}
		return width, layout.CardHeadH + 2*captionPadY
	}
	return max(meetingOvWidths[0], meetingOvHeadW(c.meetOvView)), meetingOvChrome + cardResizeBodyMin
}
func (c meetingCardWindow) sizeKey() string {
	if c.meetSnap.Presenting {
		return "presentation"
	}
	return meetingCardSize
}
func (meetingCardWindow) placed(mygo.Rectangle) {} // the window stays where it is
func (c meetingCardWindow) sync()               { c.syncMeetingOverlay() }

func (a *app) resizeMeetingCard(edges uint8, dx, dy float32) {
	a.resizeCardBy(meetingCardWindow{a}, edges, dx, dy)
}

func (a *app) endMeetingCardResize() { a.endCardResizeOf(meetingCardWindow{a}) }

func (a *app) meetingSetTargetID(code string) {
	a.meetOvUI.menu = meetingMenuNone
	a.setMeetingTranslateTarget(code)
	a.syncMeetingOverlay()
}

// meetingSetModeID switches the meeting to the mode menu's pick: its
// capture mode, captions for Subtitles, translation for Live translation.
func (a *app) meetingSetModeID(id string) {
	a.meetOvUI.menu = meetingMenuNone
	s, pick := a.meetSnap, meeting.Mode(id)
	if a.meetMgr == nil || s.ID == "" || pick == meetingModeOf(s) {
		a.syncMeetingOverlay()
		return
	}
	mode := pick
	if pick == meetingModeTranslate {
		mode = meeting.ModeMeeting
	}
	target, main := a.meetingTranslateTarget()
	captions := pick == meeting.ModeCaptions
	var err error
	if captions && !s.Presenting {
		// Captions need the meeting model: check it before the capture changes,
		// so a failed switch leaves the meeting as it was.
		err = a.meetMgr.SetPresenting(s.ID, target, main)
	}
	if err == nil && mode != s.Mode {
		a.meetingSetMode(mode)
	}
	if err == nil && !captions && s.Presenting {
		err = a.meetMgr.SetPresenting(s.ID, "", "")
	}
	if err == nil && !captions {
		if pick != meetingModeTranslate {
			target, main = "", ""
		}
		err = a.meetMgr.SetTranslate(s.ID, target, main)
	}
	if err != nil {
		a.showNotice(sessionNotice{text: meetingStartProblem(err), action: actionMeeting})
	}
	a.syncMeetingOverlay()
}

func (a *app) copyLiveMeetingTranscript() {
	a.meetOvUI.menu = meetingMenuNone
	a.copyLiveMeetingExport()
	a.toast(i18n.T("Copied"))
	a.syncMeetingOverlay()
}

// requestMeetingFinish asks before the overlay's End ends the meeting.
func (a *app) requestMeetingFinish() {
	a.meetOvUI.menu = meetingMenuNone
	a.meetOvUI.endAsk = true
	a.syncMeetingOverlay()
}

// keepMeetingRecording closes End's question: the meeting goes on.
func (a *app) keepMeetingRecording() {
	a.meetOvUI.endAsk = false
	a.syncMeetingOverlay()
}

func (a *app) requestMeetingDiscard() {
	a.meetOvUI.menu = meetingMenuNone
	a.meetOvUI.abandon = true
	a.syncMeetingOverlay()
}

func (a *app) destroyMeetingOverlay() {
	if a.meetOvWin != nil {
		a.meetOvWin.Destroy()
		a.meetOvWin = nil
		a.meetOvShown = false
		a.meetOvUI.collapsed = false
	}
}
