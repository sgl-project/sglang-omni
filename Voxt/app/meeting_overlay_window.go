package main

import (
	"time"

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
	// meetOvFrame is where sync last put the window, for the model of then
	// (meetOvPlaced); meetOvDragging: the user holds it.
	meetOvFrame    mygo.Rectangle
	meetOvPlaced   meetingOverlayModel
	meetOvRest     mygo.Rectangle // an open pill's face as it is closed (meetingPointerOn)
	meetOvWatches  bool           // watchMeetingPointer runs
	meetStop       meetingStop
	meetOvDragging bool
	meetOvResize   cardResize
	meetOvAfter    meetingAfter
	// meetOvStrip: the window is set up for the captions (no material);
	// meetOvThrough: clicks go through it; meetOvFollows: the pointer is looked for.
	meetOvStrip, meetOvThrough, meetOvFollows bool
	meetOvMaterial                            mygo.Vibrancy
	// meetTranslated is whether Meeting's lines were translated when the
	// card last left that mode, or as chosen since; nil: not known.
	meetTranslated *bool
}

// meetingAfter is the meeting that ended, for the card that says where it went.
type meetingAfter struct {
	snap  meeting.Snapshot
	saved bool // its summary is written, or none is
	// unfinished: its final pass stopped; the card offers to go on.
	unfinished bool
	closed     bool
	seq        int
}

// meetingContentProtectionHook is set in tests to observe SetContentProtection.
var meetingContentProtectionHook func(bool)

// meetingIgnoreMouseEvents is set in tests to observe caption click-through.
var meetingIgnoreMouseEvents = func(w *mygo.Window, ignore bool) { w.SetIgnoreMouseEvents(ignore) }

func (a *app) rebuildMeetingOverlay() {
	if a.meetOvTranslator == nil || a.meetOvLocale != i18n.Locale() {
		a.meetOvTranslator = i18n.NewTranslator(i18n.Locale())
		a.meetOvLocale = i18n.Locale()
	}
	snap, after := a.meetSnap, &a.meetOvAfter
	if p := a.meetOvPending; p != "" && (snap.State == meeting.StateRecording || snap.State == meeting.StatePaused) {
		snap.State = p // the press shows before the tracks have stopped or started
	}
	ended := after.snap.ID != "" && !a.meetingRecords() && snap.State != meeting.StateAsking
	finishing, percent := false, 0
	if ended {
		// The live meeting is the one that ended while its final pass runs.
		if a.meetSnap.ID == after.snap.ID && a.meetSnap.State == meeting.StateFinishing {
			finishing, percent = true, int(a.meetSnap.Progress*100)
		}
		snap = after.snap
	}
	auto, _ := a.automaticMeetingTarget()
	area, screen := mygo.Rectangle{}, mygo.Rectangle{}
	if a.overlayNative() {
		area, screen = a.meetingOverlayArea()
	}
	a.meetOvView = buildMeetingOverlayViewState(a.meetOvTranslator, snap, meetingCardInput{
		App: a.callAppName(), Collapsed: a.prefs.Features.Meeting.Collapsed,
		CaptionsTop: a.prefs.Features.Meeting.CaptionsTop, OnlyTranslation: a.prefs.Features.Meeting.OnlyTranslation, Question: a.meetOvUI.question,
		After: ended, Saved: after.saved, Finishing: finishing, Percent: percent, Unfinished: after.unfinished, Stopped: a.meetingStopped(), Font: settings.ResolveFont(a.prefs.Appearance.Font), AutoTarget: auto,
		Size: a.meetingCardSize(area), Scale: a.prefs.Appearance.Scale,
		ActionError: a.meetAction,
	})
	if ended && after.closed {
		a.meetOvView.Visible = false
	}
	a.meetOvModel = meetingOverlayLayoutModel(a.meetOvView, a.meetOvUI.menu, a.meetOvUI.over, screen.Width)
}

func (a *app) meetingOverlayStyle() meetingOverlayFaceStyle {
	return meetingOverlayFaceStyle{
		alpha:   sessionCardAlpha(a.prefs.Appearance.CardMaterial, a.prefs.Overlay.Opacity),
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
	if !a.meetOvView.Visible {
		if a.meetOvWin != nil && a.meetOvShown {
			a.meetOvWin.Hide()
			a.meetOvShown = false
		}
		a.meetOvDragging = false
		return
	}
	if a.meetOvWin == nil {
		content := meetingOverlayContent(
			func() meetingOverlayViewState { return a.meetOvView },
			func() meetingOverlayModel { return a.meetOvModel },
			meetingOverlayAfterFrame{a},
			&a.meetOvUI,
			func() meetingOverlayAnimation {
				return meetingOverlayAnimation{motion: a.overlayMotion(), phase: float64(time.Now().UnixMilli()%1e7) / 1000}
			},
			a.meetingOverlayStyle,
		)
		opts := cardWindowOptions("Voxt meeting", model.Width, model.Height, content)
		opts.Vibrancy = sessionCardVibrancy(a.prefs.Appearance.CardMaterial)
		a.meetOvMaterial = opts.Vibrancy
		a.meetOvWin = mygo.NewWindow(opts)
		a.meetOvWin.SetMovable(true)
		a.meetOvUI.pointer = a.meetingPointerOn
		a.meetOvWin.OnMove(func() { a.post(a.meetingOverlayDragged) })
	}
	a.meetingOverlayDragged()
	area, screen := a.meetingOverlayArea()
	corner := meetingCardHome(area, screen)
	at := a.prefs.Features.Meeting.CardAt
	strip := a.meetOvView.Shape == meetingShapeStrip
	switch {
	case strip && a.prefs.Features.Meeting.StripAt != nil: // a manual drag wins over the edge home
		at = a.prefs.Features.Meeting.StripAt
		corner = mygo.Point{X: at.X, Y: at.Y}
	case a.meetOvView.AtEdge:
		if a.presenting != "" {
			area = screen // no Dock, no menu bar
		}
		corner = meetingStripHome(area, screen, model.FaceW, model.FaceH, a.meetOvView.CaptionsTop)
	case at != nil:
		corner = mygo.Point{X: at.X, Y: at.Y}
	}
	if a.meetOvDragging { // under the pointer, wherever that is
		corner = meetingCardCorner(a.meetOvFrame, a.meetOvPlaced, a.meetOvUI.menuBelow)
		area = mygo.Rectangle{X: corner.X - 1e5, Y: corner.Y - 1e5, Width: 2e5, Height: 2e5}
	}
	frame, below := meetingCardFrame(model, corner, area)
	if a.meetOvResize.edges != 0 {
		frame = a.meetOvResize.resizedFrame(frame)
	}
	a.meetOvUI.menuBelow = below
	top, bottom := float64(layout.Pad), float64(layout.Pad) // the blur is the face's; the menu draws its own
	if below {
		bottom += float64(model.MenuH)
	} else {
		top += float64(model.MenuH)
	}
	material := sessionCardVibrancy(a.prefs.Appearance.CardMaterial)
	if strip { // what is behind the captions can be read through them
		material = mygo.VibrancyNone
	}
	if strip != a.meetOvStrip || material != a.meetOvMaterial {
		a.meetOvStrip = strip
		a.meetOvMaterial = material
		a.meetOvWin.SetVibrancy(material)
	}
	radius := min(float64(model.Radius), float64(model.FaceH)/2)
	blur := mygo.VibrancyStyle{Top: top, Right: layout.Pad, Bottom: bottom, Left: float64(model.Width - layout.Pad - model.FaceW), Radius: radius, Dark: a.prefs.Overlay.Dark, Light: !a.prefs.Overlay.Dark}
	a.meetOvWin.SetVibrancyStyle(blur)
	if frame != a.meetOvFrame || !a.meetOvShown {
		// The resize draws the new frame at once: the blur's corners are
		// the new ones by then, and its insets fit the new size after.
		a.meetOvWin.SetContentBounds(frame)
		a.meetOvWin.SetVibrancyStyle(blur)
	}
	a.meetOvFrame, a.meetOvPlaced, a.meetOvRest = frame, model, meetingFaceRect(frame, model, below)
	if a.meetOvUI.over {
		small := meetingOverlayLayoutModel(a.meetOvView, meetingMenuNone, false, screen.Width)
		at, _ := meetingCardFrame(small, corner, area)
		a.meetOvRest = meetingFaceRect(at, small, false)
	}
	a.meetOvWin.Invalidate()
	if rows := a.meetOvView.Rows; a.meetSnap.Presenting && len(rows) > 0 && a.meetMgr != nil {
		a.meetMgr.NoteRendered(rows[len(rows)-1].Key)
	}
	a.applyMeetingOverlayProtection()
	a.followCaptionPointer()
	if !a.meetOvShown {
		showFloating(a.meetOvWin, frame.X, frame.Y)
		a.meetOvShown = true
	}
}

// meetingOverlayDragged takes where the user moved the card to, which the
// next meeting's card shows at too.
func (a *app) meetingOverlayDragged() {
	if a.meetOvWin == nil || !a.meetOvShown || a.meetOvResize.edges != 0 {
		return // a resize moves the window itself
	}
	area, _ := a.meetingOverlayArea()
	wasDragging := a.meetOvDragging
	bounds, moved, dragging := draggedBounds(a.meetOvWin, a.meetOvFrame, wasDragging, area)
	a.meetOvDragging = dragging
	if !moved || (!wasDragging && !dragging) {
		return
	}
	a.meetOvFrame = bounds
	corner := meetingCardCorner(bounds, a.meetOvPlaced, a.meetOvUI.menuBelow)
	a.updateSettings(func(s *settings.Settings) {
		at := &settings.CardPoint{X: corner.X, Y: corner.Y}
		if a.meetOvView.Shape == meetingShapeStrip {
			s.Features.Meeting.StripAt = at
		} else {
			s.Features.Meeting.CardAt = at
		}
	})
}

// applyMeetingOverlayProtection hides the card from a shared screen, as the
// settings say; captions of the user's own talk are for the audience, who
// see them on the shared screen.
func (a *app) applyMeetingOverlayProtection() {
	hide := a.prefs.Features.Meeting.HideFromSharing && !(a.presenting != "" && a.meetOvView.Shape == meetingShapeStrip)
	if meetingContentProtectionHook != nil {
		meetingContentProtectionHook(hide)
	}
	if a.meetOvWin != nil {
		a.meetOvWin.SetContentProtection(hide)
	}
}

// meetingOverlayArea is the work area and all of the display the card is on,
// or before it shows the one it was left on, else the overlay's.
func (a *app) meetingOverlayArea() (area, screen mygo.Rectangle) {
	display := mygo.Display{}
	at := a.prefs.Features.Meeting.CardAt
	stripDragged := a.meetOvView.Shape == meetingShapeStrip && a.prefs.Features.Meeting.StripAt != nil
	if stripDragged {
		at = a.prefs.Features.Meeting.StripAt
	}
	switch {
	case a.meetOvWin != nil && a.meetOvShown && a.overlayNative():
		display = mygo.Screen.DisplayMatching(overlayWindowBounds(a.meetOvWin, false))
	case at != nil && (stripDragged || !a.meetOvView.AtEdge):
		display = mygo.Screen.DisplayMatching(mygo.Rectangle{X: at.X - meetingCardRowH, Y: at.Y - meetingCardRowH, Width: meetingCardRowH, Height: meetingCardRowH})
	default:
		area = a.overlayArea()
		if !a.overlayNative() {
			return area, area
		}
		return area, mygo.Screen.DisplayMatching(area).Bounds
	}
	return display.WorkArea, display.Bounds
}

// captionPointerEvery is how often the pointer is looked for over the captions.
const captionPointerEvery = 80 * time.Millisecond

// followCaptionPointer lets clicks through the captions to the window under
// them, but for the controls. A window that takes no clicks hears nothing
// of the pointer either, so it is looked for while the captions show.
func (a *app) followCaptionPointer() {
	if a.meetOvFollows {
		return
	}
	a.meetOvFollows = true
	a.captionPointer()
}

func (a *app) captionPointer() {
	ui := &a.meetOvUI
	if a.meetOvWin == nil || !a.meetOvView.Visible || a.meetOvView.Shape != meetingShapeStrip {
		a.meetOvFollows = false
		if a.meetOvThrough && a.meetOvWin != nil {
			meetingIgnoreMouseEvents(a.meetOvWin, false)
		}
		a.meetOvThrough = false
		return
	}
	at := overlayCursor()
	x, y := float32(at.X-a.meetOvFrame.X), float32(at.Y-a.meetOvFrame.Y)
	over, through := captionPointerAt(x, y, a.meetOvModel, ui)
	if a.meetOvDragging && overlayPointerDown() {
		// The native drag owns the events until the button is released. Making
		// the window transparent now would hand them to the window underneath.
		through = false
	}
	if through != a.meetOvThrough {
		a.meetOvThrough = through
		meetingIgnoreMouseEvents(a.meetOvWin, through)
	}
	if over != ui.over {
		ui.over = over
		a.meetOvWin.Invalidate()
	}
	a.later(captionPointerEvery, a.captionPointer)
}

// captionPointerAt reports whether the pointer at x, y of the window is on
// the captions, and whether a click there goes through them.
func captionPointerAt(x, y float32, model meetingOverlayModel, local *meetingOverlayLocalUI) (over, through bool) {
	top := float32(layout.Pad)
	if !local.menuBelow {
		top += float32(model.MenuH)
	}
	left := float32(model.Width - layout.Pad - model.FaceW)
	over = x >= left && x < left+float32(model.FaceW) && y >= top && y < top+float32(model.FaceH)
	if local.menu != meetingMenuNone {
		return over, false
	}
	for _, r := range local.controls {
		if x >= r.X && x < r.X+r.W && y >= r.Y && y < r.Y+r.H {
			return over, false
		}
	}
	for _, r := range local.captionText {
		if x >= r.X && x < r.X+r.W && y >= r.Y && y < r.Y+r.H {
			return over, true
		}
	}
	if y >= top && y < top+meetingCardRowH {
		return over, false // the card's drag row takes the mouse, the words do not
	}
	return over, true
}

// meetingCardPointer takes the pointer coming on or off a pill, which shows
// its controls under it.
func (a *app) meetingCardPointer(over bool) {
	if over != a.meetOvUI.over {
		a.meetOvUI.over = over
		a.syncMeetingOverlay()
		if over && a.overlayNative() {
			a.watchMeetingPointer()
		}
	}
}

// meetingPointerOn says whether the pointer is on the pill: on its face as
// it is, or, open, as it is closed, so that no place opens and closes it by
// turns.
func (a *app) meetingPointerOn() bool {
	at := overlayCursor()
	return pointIn(at, meetingFaceRect(a.meetOvFrame, a.meetOvPlaced, a.meetOvUI.menuBelow)) || a.meetOvUI.over && pointIn(at, a.meetOvRest)
}

// meetingFaceRect is the card's face in its window at frame.
func meetingFaceRect(frame mygo.Rectangle, model meetingOverlayModel, menuBelow bool) mygo.Rectangle {
	corner := meetingCardCorner(frame, model, menuBelow)
	return mygo.Rectangle{X: corner.X - model.FaceW, Y: corner.Y - model.FaceH, Width: model.FaceW, Height: model.FaceH}
}

func pointIn(at mygo.Point, r mygo.Rectangle) bool {
	return at.X >= r.X && at.X < r.X+r.Width && at.Y >= r.Y && at.Y < r.Y+r.Height
}

// watchMeetingPointer looks for the pointer while a pill is open: a window
// that shrank or moved under it is not told that it left.
func (a *app) watchMeetingPointer() {
	if a.meetOvWatches {
		return
	}
	a.meetOvWatches = true
	a.later(captionPointerEvery, func() {
		a.meetOvWatches = false
		if !a.meetOvUI.over || a.meetOvWin == nil || !a.meetOvShown {
			return
		}
		if !a.meetingPointerOn() {
			a.meetOvWin.Invalidate()
		}
		a.watchMeetingPointer()
	})
}

func (a *app) setMeetingCaptionsTop(top bool) {
	a.meetOvUI.menu = meetingMenuNone
	a.updateSettings(func(state *settings.Settings) {
		state.Features.Meeting.CaptionsTop = top
		state.Features.Meeting.StripAt = nil // this menu item chooses the edge home again
	})
	a.syncMeetingOverlay()
}

func (a *app) toggleMeetingMenu(menu meetingMenu) {
	if a.meetOvUI.menu == menu {
		menu = meetingMenuNone
	}
	a.meetOvUI.menu = menu
	a.syncMeetingOverlay()
}

func (a *app) setMeetingOverlayCollapsed(collapsed bool) {
	a.meetOvUI.menu, a.meetOvUI.over = meetingMenuNone, false
	a.updateSettings(func(state *settings.Settings) { state.Features.Meeting.Collapsed = collapsed })
	a.syncMeetingOverlay()
}

func (a *app) destroyMeetingOverlay() {
	if a.meetOvWin != nil {
		a.meetOvWin.Destroy()
		a.meetOvWin = nil
		a.meetOvShown, a.meetOvStrip, a.meetOvThrough = false, false, false
		a.meetOvMaterial = mygo.VibrancyNone
	}
}
