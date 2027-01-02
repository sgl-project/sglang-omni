package main

import (
	"time"

	"github.com/egoist/mygo"
	"github.com/sgl-project/sglang-omni/Voxt/internal/overlay/layout"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

// overlayState owns the session overlay's native and current-frame state.
type overlayState struct {
	overlayTranscript transcriptPreview
	bubbleTranscripts []*transcriptPreview
	ov                struct {
		win *mygo.Window
		// other is the window kept hidden: the ordinary one while win is
		// the panel shown over another app's full screen, or that panel
		// (overlayOnSpace); otherFront is its overlayFront.
		other      *mygo.Window
		otherFront overlayFront
		panel      bool // win is the panel
		shown      bool
		visible    bool
		mode       overlayMode
		w, h       int
		frame      mygo.Rectangle
		scale      float64
		live       liveFace
		// resultLeft keeps a compact preview's left edge when its result grows
		// to fit the controls. It belongs to one session and ends on a drag.
		resultLeft   cardResultLeft
		textW        map[ovSized]ovMeasured
		area         mygo.Rectangle
		cardHover    bool // the pointer is over the answer card: its letter keys bind
		pointerWatch bool // cardHovered looks again where a still pointer is (watchCardPointer)
		resize       cardResize
		long         longResults // which results are long (session_overlay_long.go)
		style        mygo.VibrancyStyle
		passThrough  bool
		reveal       bool
		fade         int
		givingPlace  int  // the fade in which the Ask card takes the window's place (overlayGivesPlace)
		fadeIn       bool // the window takes the Ask card's place: it fades in (boxGivesPlace)
		epoch        time.Time
		native       bool
		front        overlayFront // a preview floats; the answer card takes the front
		stream       streamReveal
		projection   sessionOverlayProjection
		layout       sessionOverlayLayout
		lang         langMenuState
		ui           sessionOverlayLocalUI
	}
	laterHook   func(time.Duration, func())
	measureHook func(ovSized) (float32, float32)
	measure     func(ovSized) (ovMeasured, bool)
}

// liveFace is the size session id's live text gave the bar.
type liveFace struct {
	faceW int // the face h was measured for
	id    string
	w, h  int
}

// langMenuState owns the native language or thinking menu window.
type langMenuState struct {
	win   *mygo.Window
	shown bool
	frame mygo.Rectangle
}

func (a *app) overlayNative() bool { return a.win != nil || a.ov.native }

func (a *app) later(delay time.Duration, fn func()) {
	if a.laterHook != nil {
		a.laterHook(delay, fn)
		return
	}
	if !a.overlayNative() {
		return
	}
	time.AfterFunc(delay, func() { a.post(fn) })
}

func (a *app) overlayModeNow() overlayMode {
	snapshot := a.sess
	live := snapshot.State.Live() && !snapshot.Try
	// Only the active session or the card it is continuing owns the panel.
	haveCard := a.answer.open || a.bgVisible() || a.emptyCard && !a.box.open
	card := haveCard && (!live || a.cardSessionLive() || snapshot.ID == a.boxDictationID)
	switch {
	case a.notice != nil && (!live && a.taskInFront() || a.notice.over && !card && !a.box.open):
		return ovNotice
	case a.taskInFront() && (!live || snapshot.Task):
		return ovHidden
	case card && a.answer.inserting:
		return ovHidden
	case live && !a.answer.open && !a.box.open && !a.writingAnswer() && usesRecordingPreview(snapshot):
		// Translate and Rewrite write over the transcription preview. Do not
		// close it for a working capsule or a streaming card too early.
		return ovRecording
	case !a.guestBesideBox() && (card || live && (a.writingAnswer() || a.boxWriting())): // the Rewrite card draws the sent turn
		return ovAnswer
	case live && (snapshot.ID == a.boxDictationID || snapshot.State == session.Delivering && snapshot.Pasting || a.taskVoiceOnCard()):
		return ovHidden
	case live && a.box.open && snapshot.ID == a.boxSessionID():
		// The Rewrite card shows its own session until the answer takes
		// its place: no pill beside or after it (wall 122).
		return ovHidden
	case live && (snapshot.State == session.Recording || snapshot.State == session.Reading):
		// Reading a selection, the bar shows as it starts: most often there is
		// none and it records next, and "Translating" flashed before the bar.
		return ovRecording
	case live:
		return ovWorking
	case a.notice != nil && !a.box.open:
		return ovNotice
	}
	return ovHidden
}

// sessionOverlayWindowOptions leaves StateKey empty because the pill and
// card share this window; restored bounds would move the next mode.
func sessionOverlayWindowOptions(frame mygo.Rectangle, content mygo.Content) mygo.WindowOptions {
	opts := cardWindowOptions("Voxt", frame.Width, frame.Height, content)
	opts.Vibrancy = mygo.VibrancyHUD
	opts.X, opts.Y = frame.X, frame.Y
	return opts
}

// newOverlayWin creates the overlay window at frame: an ordinary one, or
// a panel (overlayOnSpace).
func (a *app) newOverlayWin(frame mygo.Rectangle, panel bool) *mygo.Window {
	content := sessionOverlayContent(
		func() *sessionOverlayViewState {
			a.refreshSessionOverlay(time.Now())
			return a.ov.projection.drawn()
		},
		func() sessionOverlayLayout { return a.currentSessionOverlayLayout() },
		a,
		sessionOverlayLocal{Overlay: &a.ov.ui, Card: &a.answer.ui},
		func() sessionOverlayAnimation {
			return sessionOverlayAnimation{Motion: a.overlayMotion(), Phase: a.overlayPhase(), Wave: a.overlayWave()}
		},
		a.postSessionOverlayMeasurements,
		func() { a.ov.reveal = false; a.post(a.revealOverlay) },
	)
	opts := sessionOverlayWindowOptions(scaledCardFrame(frame, a.prefs.Appearance.Scale), hudContent(scaledSessionOverlayContent(
		func() float64 { return a.prefs.Appearance.Scale }, drawnThen(content, a.syncOverlayMaterial)))) // it follows a card's face on its way to its size
	opts.Panel = panel
	win := mygo.NewWindow(opts)
	win.OnMove(func() { a.post(a.overlayDragged) })
	return win
}

// overlayOnSpace makes the overlay window, about to show, one that shows
// on the user's Space (spaceSwap): over another app's full screen, where
// macOS shows no ordinary window of an app with a Dock icon, a panel, as
// the Rewrite card's (boxPanel). It reports whether it changed windows.
// Main thread.
func (a *app) overlayOnSpace(frame mygo.Rectangle) bool {
	show, keep, panel := spaceSwap(a.ov.win, a.ov.other, a.ov.panel, func() *mygo.Window {
		win := a.newOverlayWin(frame, true)
		win.SetIgnoreMouseEvents(a.ov.passThrough)
		return win
	})
	if show == a.ov.win {
		return false
	}
	a.closeOverlayPreviews() // they are the hidden window's
	a.overlayTranscript, a.bubbleTranscripts = transcriptPreview{}, nil
	a.ov.win, a.ov.other, a.ov.panel = show, keep, panel
	a.ov.front, a.ov.otherFront = a.ov.otherFront, a.ov.front
	if panel {
		a.ov.front.front.floats = true // VoxtNew never comes in front with it
	}
	show.SetIgnoreMouseEvents(a.ov.passThrough)
	if a.ov.style != (mygo.VibrancyStyle{}) {
		show.SetVibrancyStyle(a.ov.style)
	}
	return true
}

// spaceSwap picks the window to show on the user's Space: the ordinary
// one, or, off it (another app's full screen), the panel, which newPanel
// creates the first time. cur is shown last, other kept hidden, and
// panel says cur is the panel. It returns them for this show.
func spaceSwap[W interface {
	comparable
	IsOnActiveSpace() bool
}](cur, other W, panel bool, newPanel func() W) (show, keep W, isPanel bool) {
	ordinary := cur
	if panel {
		ordinary = other // a panel is on every Space: ask the ordinary one
	}
	want := !ordinary.IsOnActiveSpace()
	if want == panel {
		return cur, other, panel
	}
	var none W
	if other == none {
		other = newPanel()
	}
	return other, cur, want
}

func (a *app) overlaySync() {
	defer a.syncHotkeys()
	// Show the incoming window before hiding the outgoing one.
	if a.box.open && a.taskInFront() {
		defer a.boxSync()
	}
	defer a.syncTaskPanel()
	a.keepSessions()
	if a.box.open && !a.taskInFront() {
		defer a.boxSync()
	}
	a.paceDraft()
	a.refreshSessionOverlay(time.Now())
	mode := a.overlayModeNow()
	was := a.ov.shown
	if mode == ovHidden {
		a.ov.mode, a.ov.shown = mode, false
		a.ov.live = liveFace{}
		a.ov.resultLeft.ok = false
		a.ov.resize = cardResize{} // nor a resize it cut short
		if was {
			a.releaseVoice()
			a.overlayFadeOut()
		}
		a.syncLangMenu()
		return
	}
	if !was {
		a.ov.area = a.overlayArea()
	}
	a.overlayDragged()
	width, height := a.overlayFace(mode)
	frame := a.overlayFrame(mode, width, height)
	defer a.syncLangMenu()
	if a.overlayNative() && a.boxHoldsCard(mode) {
		// Rewrite's card draws its answer itself: one window from the
		// shortcut to the last follow-up (wall 122). The window is not
		// shown or resized here, so its fade and frame stay as they are:
		// a bump would cancel a running fade-out's hide.
		a.ov.mode, a.ov.w, a.ov.h = mode, width, height
		a.ov.shown = false
		if was {
			a.overlayFadeOut()
		}
		return
	}
	scale := a.prefs.Appearance.Scale
	moved := frame != a.ov.frame || scale != a.ov.scale
	a.ov.mode, a.ov.w, a.ov.h, a.ov.frame = mode, width, height, frame
	a.ov.scale = scale
	a.ov.shown, a.ov.ui.face.foldAt = true, time.Time{}
	a.ov.fade++
	a.ov.visible = true
	if a.ov.epoch.IsZero() {
		a.ov.epoch = time.Now()
	}
	if !a.overlayNative() {
		a.syncPassThrough()
		return
	}
	if a.ov.win == nil {
		a.ov.win = a.newOverlayWin(frame, false)
		a.ov.passThrough = false
		moved = true
	}
	if !was && a.overlayOnSpace(frame) {
		moved = true
	}
	a.syncPassThrough()
	if !was {
		a.ov.win.SetOpacity(0)
		a.ov.reveal = true
		sequence := a.ov.fade
		a.later(ovRevealMax, func() {
			if a.ov.fade == sequence && a.ov.shown && a.ov.reveal {
				a.revealOverlay()
			}
		})
	}
	if moved {
		a.ov.win.SetContentBounds(scaledCardFrame(frame, a.prefs.Appearance.Scale))
	}
	a.syncOverlayMaterial()
	a.ov.win.Invalidate()
	if !was {
		showFloating(a.ov.win, frame.X, frame.Y)
	}
	a.ov.front.sync(a.ov.win, mode == ovAnswer, !was, a.answer.id, func() cardMay { return a.cardMayTake(a.answer.target.PID) })
}

func (a *app) currentSessionOverlayLayout() sessionOverlayLayout {
	model := a.ov.layout
	model.Width, model.Height = a.ov.w, a.ov.h
	model.Radius = faceRadius(a.prefs.Overlay, a.ov.mode, a.ov.h)
	model.Alpha = layout.FaceAlpha(a.prefs.Overlay.Opacity)
	model.Palette = a.prefs.Appearance.Palette
	model.CardTint = a.prefs.Appearance.CardTint
	model.ReadingFont = settings.ResolveFont(a.prefs.Appearance.Font)
	model.DarkFace = a.prefs.Overlay.Dark
	model.BlackFace = a.prefs.Appearance.Theme == settings.ThemeBlack
	model.ShowTime, model.LiveLines = a.prefs.Overlay.ShowTime, a.prefs.Overlay.LiveLines
	model.AlignLeft = a.prefs.Overlay.Align == settings.AlignLeft
	model.Top = a.voiceOpensDown(a.ov.area)
	model.Reveal, model.Measured = a.ov.reveal, a.ov.textW
	return model
}

type cardResultLeft struct {
	session string
	x       int
	ok      bool
}

// cardPlacement is the previous and current geometry of one card window.
// The overlay and Rewrite's box share the placement and result-left rules.
type cardPlacement struct {
	area               mygo.Rectangle
	mode, previousMode overlayMode
	width, height      int
	shown              bool
	previousWidth      int
	previousFrame      mygo.Rectangle
	resize             cardResize
	sizeKey            string
	sessionID          string
}

func (a *app) overlayFrame(mode overlayMode, width, height int) mygo.Rectangle {
	return a.cardWindowFrame(cardPlacement{
		area: a.ov.area, mode: mode, previousMode: a.ov.mode,
		width: width, height: height, shown: a.ov.shown,
		previousWidth: a.ov.w, previousFrame: a.ov.frame,
		resize: a.ov.resize, sizeKey: (answerCardWindow{a}).sizeKey(),
		sessionID: a.ov.projection.view.SessionID,
	})
}

func (a *app) cardWindowFrame(p cardPlacement) mygo.Rectangle {
	frame := a.voiceFrame(p.area, p.width, p.height)
	if r := p.resize; r.edges != 0 && r.key == p.sizeKey {
		a.ov.resultLeft.ok = false
		return r.resizedFrame(frame) // on the screen once let go
	}
	if p.mode != ovAnswer || a.prefs.Overlay.LiveLines {
		a.ov.resultLeft.ok = false
		if (mode == ovRecording || mode == ovWorking) && a.guestBesideBox() && !a.hold.on {
			if card, ok := a.besideCardFrame(); ok {
				return a.besidePillFrame(frame, card, a.ov.area)
			}
		}
		return frame
	}
	if a.ov.resultLeft.ok && a.ov.resultLeft.session != p.sessionID {
		a.ov.resultLeft.ok = false
	}
	if a.hold.on {
		a.ov.resultLeft.ok = false
		return frame
	}
	switch {
	case a.ov.resultLeft.ok && p.shown && p.previousWidth > 0:
		// Only a card that already has a frame can reuse its result anchor.
		// A headless Rewrite box has no native frame yet and must not borrow
		// the overlay's coordinates.
		frame.X = a.ov.resultLeft.x
	case p.shown && p.previousWidth > 0 && p.width > p.previousWidth && (p.previousMode == ovRecording || p.previousMode == ovAnswer):
		// The measured controls can widen a compact result once. Grow from its
		// preview's left edge instead of recentering the whole card.
		frame.X = p.previousFrame.X
		a.ov.resultLeft = cardResultLeft{session: p.sessionID, x: frame.X, ok: true}
	}
	// resultLeft replaces the centred frame after voiceFrame kept it on the
	// screen. Apply that rule again: a card at the right edge moves left when
	// its content needs more room.
	return a.onScreen(frame, p.area)
}

// overlayDraggedTo takes the window the user holds at bounds.
func (a *app) overlayDraggedTo(bounds mygo.Rectangle) {
	if a.holdCard(bounds, &a.ov.frame, &a.ov.area) {
		a.overlayRestyle() // the Fill size is as wide as this display
	}
	a.syncLangMenu()
}

// syncPassThrough gives the window the pointer back after a fade-out: the
// recording's bar takes it too, to be dragged.
func (a *app) syncPassThrough() {
	if !a.ov.passThrough {
		return
	}
	a.ov.passThrough = false
	if a.ov.win != nil {
		a.ov.win.SetIgnoreMouseEvents(false)
	}
}

const ovRevealMax = 120 * time.Millisecond

func (a *app) revealOverlay() {
	a.ov.reveal = false
	fade := a.ov.fadeIn
	a.ov.fadeIn = false
	if a.ov.win == nil || !a.ov.shown {
		return
	}
	if !fade {
		a.ov.win.SetOpacity(1)
		return
	}
	a.fadeSteps(panelFade, func(part float64) {
		if a.ov.win != nil && a.ov.shown {
			a.ov.win.SetOpacity(part)
		}
	})
}

func (a *app) syncOverlayMaterial() {
	if a.ov.win == nil {
		return
	}
	style := floatingVibrancyStyle(faceRadius(a.prefs.Overlay, a.ov.mode, a.ov.h), a.prefs.Overlay.Dark)
	if a.ov.mode != ovNotice {
		style = a.ov.ui.face.material(style, a.ov.w, a.ov.h)
	}
	if style != a.ov.style {
		a.ov.style = style
		a.ov.win.SetVibrancyStyle(style)
	}
}

func (a *app) overlayFadeOut() {
	a.ov.fade++
	sequence := a.ov.fade
	current := func() bool { return a.ov.fade == sequence && !a.ov.shown }
	hide := func() {
		if !current() {
			return
		}
		a.ov.visible, a.ov.ui.face.foldAt = false, time.Time{}
		if a.ov.win != nil {
			a.ov.win.Hide()
		}
		a.closeOverlayPreviews()
	}
	if a.prefs.Appearance.ReduceMotion {
		hide()
		return
	}
	if a.ov.win != nil && !a.ov.passThrough {
		// The last frame stays while it fades: its buttons no longer act.
		a.ov.passThrough = true
		a.ov.win.SetIgnoreMouseEvents(true)
	}
	dim := func(opacity float64) func() {
		return func() {
			if current() && a.ov.win != nil {
				a.ov.win.SetOpacity(opacity)
			}
		}
	}
	if held := a.ov.projection.drawn(); held.Mode == ovAnswer {
		// The card rolls back up as it fades (sheetFace).
		a.ov.ui.face.foldAt = time.Now()
		if a.ov.win != nil {
			a.ov.win.Invalidate()
		}
		for at := frameTime; at < layout.CardFold; at += frameTime {
			a.later(at, dim(1-at.Seconds()/layout.CardFold.Seconds()))
		}
		a.later(layout.CardFold, hide)
		return
	}
	dim(0.6)()
	a.later(layout.FadeStep, dim(0.25))
	a.later(2*layout.FadeStep, hide)
}

// overlayFace is the face's size for mode. While the window is dragged a guessed
// size waits for the measured one: each frame set holds the drag up.
func (a *app) overlayFace(mode overlayMode) (int, int) {
	width, height, exact := a.overlaySize(mode)
	if a.hold.on && !exact && mode == a.ov.mode && a.ov.w > 0 {
		return a.ov.w, a.ov.h
	}
	return width, height
}

func (a *app) overlayRestyle() {
	if a.box.open {
		a.boxSync()
	}
	if !a.ov.shown {
		return
	}
	a.overlayDragged()
	a.refreshSessionOverlay(time.Now())
	width, height := a.overlayFace(a.ov.mode)
	frame := a.overlayFrame(a.ov.mode, width, height)
	scale := a.prefs.Appearance.Scale
	moved := frame != a.ov.frame || scale != a.ov.scale
	a.ov.w, a.ov.h, a.ov.frame = width, height, frame
	a.ov.scale = scale
	a.syncLangMenu()
	a.syncPassThrough()
	if a.ov.win == nil {
		return
	}
	if moved {
		a.ov.win.SetContentBounds(scaledCardFrame(frame, a.prefs.Appearance.Scale))
	}
	a.syncOverlayMaterial()
	a.ov.win.Invalidate()
}

// note (luojiaxuan): overlayStyleChanged applies new overlay settings to every open overlay
// window: the card, the Rewrite box and the pill (overlayRestyle), and the
// meeting overlay and the meeting-detected card, whose blur takes the face's
// radius and Colours when they sync. The meeting windows stay out of
// overlayRestyle, which runs on every measured size.
func (a *app) overlayStyleChanged() {
	a.overlayRestyle()
	if a.meetOvShown {
		a.syncMeetingOverlay()
	}
	if a.ask.shown {
		a.syncMeetingAsk()
	}
	a.syncTaskPanel()
	if len(a.panel.result.rows) > 0 {
		a.drawTaskResults()
	}
}

// invalidatePaletteOverlays redraws the overlay windows in a new palette.
func (a *app) invalidatePaletteOverlays() {
	for _, window := range []*mygo.Window{a.ov.win, a.ov.lang.win, a.meetOvWin, a.panel.win.w, a.panel.result.win} {
		if window != nil {
			window.Invalidate()
		}
	}
	if a.box.win != nil {
		a.box.win.Invalidate()
	}
}

func (a *app) closeOverlay() {
	a.closeLangWindow()
	if a.ov.win != nil {
		a.ov.win.Destroy()
		a.ov.win = nil
		a.ov.front = overlayFront{} // a new window starts above the others
	}
	if a.ov.other != nil {
		a.ov.other.Destroy()
		a.ov.other, a.ov.otherFront = nil, overlayFront{}
	}
	a.ov.panel = false
	a.overlayTranscript = transcriptPreview{}
	a.bubbleTranscripts = nil
	a.ov.shown, a.ov.visible = false, false
}
