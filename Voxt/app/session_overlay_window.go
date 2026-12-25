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
		live       struct {
			id string
			w  int
		}
		textW          map[ovSized]ovMeasured
		area           mygo.Rectangle
		dragged        struct{ x, y int }
		dragging       bool // the user is moving the window (overlayDragged)
		cardDragged    struct{ x, y int }
		cardDraggedSet bool
		cardHover      bool // the pointer is over the answer card: its letter keys bind
		pointerWatch   bool // cardHovered looks again where a still pointer is (watchCardPointer)
		resize         cardResize
		style          mygo.VibrancyStyle
		passThrough    bool
		reveal         bool
		fade           int
		epoch          time.Time
		native         bool
		front          overlayFront // a preview floats; the answer card takes the front
		stream         streamReveal
		projection     sessionOverlayProjection
		layout         sessionOverlayLayout
		lang           langMenuState
		ui             sessionOverlayLocalUI
	}
	// pill is the session pill's own window, for while the answer card
	// holds the overlay window (wall 116, session_pill_window.go).
	pill struct {
		win     *mygo.Window
		shown   bool
		visible bool
		mode    overlayMode
		w, h    int
		frame   mygo.Rectangle
		live    struct {
			id string
			w  int
		}
		textW       map[ovSized]ovMeasured
		area        mygo.Rectangle
		dragged     struct{ x, y int }
		dragging    bool // as ov.dragging
		style       mygo.VibrancyStyle
		passThrough bool
		reveal      bool
		fade        int
		epoch       time.Time
		projection  sessionOverlayProjection
		layout      sessionOverlayLayout
	}
	laterHook   func(time.Duration, func())
	measureHook func(ovSized) (float32, float32)
	measure     func(ovSized) (ovMeasured, bool)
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
	// A run without a card leaves the card on screen (wall 116, 177): the card keeps
	// the overlay window, the session's pill gets its own (pillModeNow).
	// A session without a card keeps the empty card, for its session row.
	haveCard := a.answer.open || a.bgVisible() || a.emptyCard && !a.box.open
	card := haveCard && (!live || a.cardSessionLive() || a.bgVisible() || a.leavesCard(snapshot.Kind, snapshot.Try))
	switch {
	case a.notice != nil && (a.notice.over || !live && a.taskInFront()):
		return ovNotice
	case a.taskInFront() && (!live || snapshot.Task):
		return ovHidden
	case card && a.answer.inserting:
		return ovHidden
	case card, live && (a.writingAnswer() || a.boxWriting()): // the Rewrite card draws the sent turn
		return ovAnswer
	case live && (snapshot.State == session.Delivering || a.taskVoiceOnCard()):
		return ovHidden
	case live && a.box.open && snapshot.ID == a.boxSessionID():
		// The Rewrite card shows its own session until the answer takes
		// its place: no pill beside or after it (wall 122).
		return ovHidden
	case live && snapshot.State == session.Recording:
		return ovRecording
	case live:
		return ovWorking
	case a.notice != nil:
		return ovNotice
	}
	return ovHidden
}

// pillModeNow is what the session pill's own window shows (wall 116):
// a card-less session's pill or a notice while the card holds the
// overlay window. The card's own session (its recording, its streaming
// answer, whatever its kind) already shows in the card, never here; so
// does a run whose result streams into the card (it flashed beside it).
func (a *app) pillModeNow(main overlayMode) overlayMode {
	snapshot := a.sess
	if live := snapshot.State.Live() && !snapshot.Try && !snapshot.Card; live && main != ovRecording && main != ovWorking && a.leavesCard(snapshot.Kind, false) {
		switch {
		case snapshot.State == session.Delivering || a.taskVoiceOnCard():
			return ovHidden
		case snapshot.State == session.Recording:
			return ovRecording
		default:
			return ovWorking
		}
	}
	if main == ovAnswer && a.notice != nil && !a.notice.over {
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
	opts := sessionOverlayWindowOptions(frame, hudContent(content))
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

func (a *app) saveCardDrag() {
	a.ov.cardDragged = a.ov.dragged
	a.ov.cardDraggedSet = true
}

func (a *app) overlaySync() {
	defer a.syncHotkeys()
	defer a.syncTaskPanel() // tasks_panel.go: it gives way to a recording and a card
	a.keepSessions()        // session_keep.go: every change of the sessions ends here
	if a.box.open {
		defer a.boxSync() // the Rewrite card draws the answer card's state
	}
	a.paceDraft()
	a.refreshSessionOverlay(time.Now())
	mode := a.overlayModeNow()
	defer a.pillOverlaySync(mode) // the session pill's own window (wall 116)
	was := a.ov.shown
	if mode == ovAnswer && a.ov.mode != ovAnswer && a.ov.cardDraggedSet {
		a.ov.dragged = a.ov.cardDragged
	} else if mode != ovAnswer && a.ov.mode == ovAnswer {
		a.saveCardDrag()
	}
	if (a.ov.mode == ovRecording || a.ov.mode == ovWorking) && (mode == ovHidden || mode == ovNotice) && !a.ov.cardDraggedSet {
		a.saveCardDrag()
	}
	if mode == ovHidden {
		if !a.box.open {
			a.slotPin = nil // no card left to keep in place
		}
		a.ov.mode, a.ov.shown = mode, false
		a.ov.live.id, a.ov.live.w = "", 0
		a.ov.dragged.x, a.ov.dragged.y = 0, 0
		a.ov.dragging = false
		if was {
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
	moved := frame != a.ov.frame
	a.ov.mode, a.ov.w, a.ov.h, a.ov.frame = mode, width, height, frame
	a.ov.shown = true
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
		a.overlayDraggedAt(a.ov.win.ContentBounds())
		frame = a.overlayFrame(mode, width, height)
		a.ov.frame = frame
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
			if a.ov.fade == sequence && a.ov.shown {
				a.revealOverlay()
			}
		})
	}
	if moved {
		a.ov.win.SetContentBounds(frame)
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
	model.Alpha = layout.FaceAlpha(a.prefs.Overlay)
	model.Palette = a.prefs.Appearance.Palette
	model.ReadingFont = settings.ResolveFont(a.prefs.Appearance.Font)
	model.DarkFace = a.prefs.Overlay.Dark
	model.ShowTime, model.LiveLines = a.prefs.Overlay.ShowTime, a.prefs.Overlay.LiveLines
	model.AlignLeft = a.prefs.Overlay.Align == settings.AlignLeft
	model.Top = a.prefs.Overlay.Position == "top"
	model.Reveal, model.Measured = a.ov.reveal, a.ov.textW
	return model
}

func (a *app) overlayFrame(mode overlayMode, width, height int) mygo.Rectangle {
	frame, area := layout.Frame(a.ov.area, a.prefs.Overlay, width, height), a.ov.area
	frame.X, frame.Y = frame.X+a.ov.dragged.x, frame.Y+a.ov.dragged.y
	if a.ov.dragging {
		return frame // the user's place: back on the screen once it is let go
	}
	if mode == ovAnswer && a.ov.resize.edges != 0 {
		return a.ov.resize.resizedFrame(frame) // as dragging: on the screen once let go
	}
	if mode != ovAnswer {
		return a.onScreen(frame, area) // the pill keeps its own place
	}
	return a.pinnedFrame(frame, area)
}

// pinnedFrame is frame at slotPin's top-left when a session switch set
// one, kept on the screen.
func (a *app) pinnedFrame(frame, area mygo.Rectangle) mygo.Rectangle {
	if a.slotPin != nil {
		frame.X, frame.Y = a.slotPin.X, a.slotPin.Y
	}
	return a.onScreen(frame, area)
}

func (a *app) onScreen(frame, area mygo.Rectangle) mygo.Rectangle {
	frame.X = min(max(frame.X, area.X-layout.Pad), area.X+area.Width-frame.Width+layout.Pad)
	frame.Y = min(max(frame.Y, area.Y-layout.Pad), area.Y+area.Height-frame.Height+layout.Pad)
	return frame
}

func (a *app) overlayDraggedTo(bounds mygo.Rectangle) {
	a.slotPin = nil
	x, y := layout.Place(a.ov.area, a.prefs.Overlay, bounds.Width, bounds.Height) // the window's own size: a resize may be on its way
	a.ov.dragged.x, a.ov.dragged.y = bounds.X-x, bounds.Y-y
	a.ov.frame.X, a.ov.frame.Y = bounds.X, bounds.Y
	area := ovTestArea
	if a.overlayNative() {
		area = mygo.Screen.DisplayMatching(bounds).WorkArea
	}
	if area != a.ov.area {
		a.ov.area = area
		a.ov.dragged.x, a.ov.dragged.y = 0, 0
		a.refreshSessionOverlay(time.Now())
		width, height := a.overlayFace(a.ov.mode)
		anchor := layout.Frame(a.ov.area, a.prefs.Overlay, width, height)
		a.ov.dragged.x, a.ov.dragged.y = bounds.X-anchor.X, bounds.Y-anchor.Y
		a.overlayRestyle()
	}
	if a.ov.mode == ovAnswer {
		a.saveCardDrag()
	}
	a.syncLangMenu()
}

func (a *app) overlayDraggedAt(bounds mygo.Rectangle) {
	x, y := layout.Place(a.ov.area, a.prefs.Overlay, bounds.Width, bounds.Height)
	a.ov.dragged.x, a.ov.dragged.y = bounds.X-x, bounds.Y-y
	if a.ov.mode == ovAnswer {
		a.saveCardDrag()
	}
}

func (a *app) syncPassThrough() {
	pill := &a.ov.projection.view.Pill
	pass := (a.ov.mode == ovRecording || a.ov.mode == ovWorking && !pill.CanSkip && !pill.CanThink) && !a.prefs.Overlay.LiveLines
	if pass == a.ov.passThrough {
		return
	}
	a.ov.passThrough = pass
	if a.ov.win != nil {
		a.ov.win.SetIgnoreMouseEvents(pass)
	}
}

const ovRevealMax = 120 * time.Millisecond

func (a *app) revealOverlay() {
	a.ov.reveal = false
	if a.ov.win != nil && a.ov.shown {
		a.ov.win.SetOpacity(1)
	}
}

func (a *app) syncOverlayMaterial() {
	if a.ov.win == nil {
		return
	}
	style := floatingVibrancyStyle(faceRadius(a.prefs.Overlay, a.ov.mode, a.ov.h), a.prefs.Overlay.Dark)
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
		a.ov.visible = false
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
	dim(0.6)()
	a.later(layout.FadeStep, dim(0.25))
	a.later(2*layout.FadeStep, hide)
}

// overlayFace is the face's size for mode. While the window is dragged a guessed
// size waits for the measured one: each frame set holds the drag up.
func (a *app) overlayFace(mode overlayMode) (int, int) {
	width, height, exact := a.overlaySize(mode)
	if a.ov.dragging && !exact && mode == a.ov.mode && a.ov.w > 0 {
		return a.ov.w, a.ov.h
	}
	return width, height
}

func (a *app) overlayRestyle() {
	if a.box.open {
		a.boxSync()
	}
	if !a.ov.shown {
		// note (luojiaxuan): The pill window can show without the card's: while the Rewrite box
		// holds the card (overlaySync's).
		if a.pill.shown {
			a.pillOverlaySync(a.ov.mode)
		}
		return
	}
	a.overlayDragged()
	a.refreshSessionOverlay(time.Now())
	width, height := a.overlayFace(a.ov.mode)
	frame := a.overlayFrame(a.ov.mode, width, height)
	moved := frame != a.ov.frame
	a.ov.w, a.ov.h, a.ov.frame = width, height, frame
	a.syncLangMenu()
	a.syncPassThrough()
	// The card moved: the pill window moves with it (overlaySync's).
	defer a.pillOverlaySync(a.ov.mode)
	if a.ov.win == nil {
		return
	}
	if moved {
		a.ov.win.SetContentBounds(frame)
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
}

// invalidatePaletteOverlays redraws the overlay windows in a new palette.
func (a *app) invalidatePaletteOverlays() {
	for _, window := range []*mygo.Window{a.ov.win, a.ov.lang.win, a.meetOvWin, a.pill.win} {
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
	a.closePillOverlay()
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

func (a *app) overlayMotion() bool { return a.overlayNative() && !a.prefs.Appearance.ReduceMotion }

// overlayWave gives the waveform's bars at a time, gliding between the
// levels as they come (a.wave, fed in sessionChanged as they arrive), for
// the waveform's drawing to ask at every frame it paints; nil when nothing
// records or nothing moves, and the bars are the levels' own. It feeds the
// player too, which changes nothing for levels it has and shows a snapshot
// set without sessionChanged (the overlay's check) as it is.
func (a *app) overlayWave() func(time.Time) layout.Wave {
	if !a.overlayMotion() || a.sess.State != session.Recording {
		return nil
	}
	a.wave.Feed(a.sess.ID, a.sess.Levels, a.sess.LevelCount, time.Now())
	return a.wave.Bars
}

func (a *app) overlayPhase() float64 {
	if !a.overlayMotion() || a.ov.epoch.IsZero() {
		return 0
	}
	return time.Since(a.ov.epoch).Seconds()
}
