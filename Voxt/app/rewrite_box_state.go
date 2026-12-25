package main

import (
	"bytes"
	"slices"
	"strings"
	"time"

	"github.com/egoist/mygo"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/overlay/layout"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
	"github.com/sgl-project/sglang-omni/Voxt/internal/uitext"
)

// boxVoiceLine is the recognised instruction, live or kept for a resend.
func (a *app) boxVoiceLine() string {
	b := &a.box
	if b.session != "" && a.sess.ID == b.session && a.sess.State.Live() {
		switch {
		case a.sess.Polishing:
			return i18n.T("Polishing the instruction…") // what was heard shows above it until then
		case a.sess.State == session.Recording, a.sess.State == session.Recognizing && a.sess.Partial != "":
			return a.sess.Partial // the live text stays while the last of it is recognised (VX-141)
		case a.sess.State == session.Recognizing:
			return i18n.T("Recognising…")
		case a.sess.Spoken != "":
			return a.sess.Spoken // the model works: what it was asked stays
		}
	}
	return b.instruction
}

func (a *app) boxSubtitle(selection string) string {
	if a.box.err != "" {
		return a.box.err
	}
	if a.boxIdle() {
		return i18n.T("Say or type what to write")
	}
	if a.sess.ID == "" || a.sess.ID != a.boxSessionID() || !a.sess.State.Live() {
		return ""
	}
	if a.sess.State != session.Recording {
		// The card stays while the model works (wall 122): it says so
		// where the pill did.
		if a.sess.State == session.Recognizing {
			return ""
		}
		return uitext.WorkingText(a.sess)
	}
	if selection != "" {
		return i18n.T("Listening… say how to change the selected text")
	}
	if a.boxAnswered() {
		return i18n.T("Listening… say what to change in the answer")
	}
	return i18n.T("Listening… say what to write")
}

func (a *app) boxViewState() rewriteBoxViewState {
	box := &a.box
	// A selection read through the copy fallback is still the selection,
	// not the clipboard's content: one label for both.
	selectionSource := i18n.T("Selected text")
	thumbnails := slices.Clone(box.thumbs)
	imageInfo := slices.Clone(box.imageInfo)
	if !box.automaticImageSuppressed && len(thumbnails) == 0 && a.sess.ID != "" && a.sess.ID == a.boxSessionID() && len(a.sess.ImagePreview) > 0 {
		if !bytes.Equal(box.autoImage, a.sess.ImagePreview) || box.autoKind != a.sess.ImagePreviewKind {
			box.autoImage = bytes.Clone(a.sess.ImagePreview)
			box.autoKind = a.sess.ImagePreviewKind
			box.autoThumb, _ = decodeBoxBitmap(a.sess.ImagePreview)
			label := i18n.T("Copied image")
			if a.sess.ImagePreviewKind == "window" {
				label = i18n.T("Screenshot")
			}
			box.autoInfo = boxImageCaption(box.autoThumb, label)
		}
		thumbnails = append(thumbnails, box.autoThumb)
		imageInfo = append(imageInfo, box.autoInfo)
	}
	selection := a.boxSelection()
	resendReview := box.sending != "" && box.shown && a.sess.ID == box.sending && a.sess.ImagePreviewKind == "window" && len(a.sess.ImagePreview) > 0
	recording := box.session != "" && a.sess.ID == box.session && a.sess.State == session.Recording
	state := rewriteBoxViewState{
		Sessions:  a.taskSessionChips(false),
		Selection: selection, Conversation: a.boxConversing(), SelectionBlock: newBoxTextSegment(selection, selectionSource, true), Text: box.text, TextSegments: slices.Clone(box.textSegments),
		Thumbnails: thumbnails, ImageInfo: imageInfo, ManualImages: len(box.images), VoiceLine: a.boxVoiceLine(), EditorPlaceholder: boxPlaceholder(box.quiet, selection), Subtitle: a.boxSubtitle(selection), SubtitleError: box.err != "",
		CanSend: resendReview || box.sending == "" && (box.session != "" && a.sess.ID == box.session && (a.sess.State == session.Recording || a.sess.State == session.Recognizing && a.sess.ImagePreviewKind == "window" && len(a.sess.ImagePreview) > 0) || box.session == "" && box.instruction != ""),
		Limit:   box.limit, FocusText: box.focusText, ShowTip: box.showTip,
		cardVoiceState: a.cardVoice(recording), EnterSends: !recording || a.prefs.Features.ReturnFinishes,
		Radius: faceRadius(a.prefs.Overlay, ovAnswer, boxWinH), Alpha: layout.FaceAlpha(a.prefs.Overlay), Palette: a.prefs.Appearance.Palette, ReadingFont: settings.ResolveFont(a.prefs.Appearance.Font), DarkFace: a.prefs.Overlay.Dark,
	}
	if state.Conversation {
		state.Card, state.CardSessionID, state.CardWidth = a.boxCardView(), a.ov.projection.view.SessionID, a.boxFaceWidth()
	}
	if a.boxSent() { // the sent turn shows them: the composer is empty again
		state.Thumbnails, state.ImageInfo, state.Selection, state.SelectionBlock, state.VoiceLine = nil, nil, "", boxTextSegment{}, ""
		if !box.typedFollowUp { // a typed follow-up took its text; what is there now is new
			state.Text, state.TextSegments = "", nil
		}
	}
	if (a.boxAnswered() && box.instruction == "" || a.boxIdle()) && !a.sess.State.Live() && strings.TrimSpace(a.boxTextContent()) != "" {
		state.CanSend = true // a typed follow-up, or a new session's first instruction
	}
	// The microphone asks for the next instruction by voice as the first
	// one was asked; the Rewrite shortcut does the same.
	state.CanSpeak = (a.boxAnswered() || a.boxIdle()) && !a.sess.State.Live()
	if keys := a.prefs.Features.Rewrite.Hotkeys; len(keys) > 0 {
		state.SpeakKeys = chordLabel(keys[0].Keys)
	}
	if state.Subtitle == "" && a.boxAnswered() {
		state.Subtitle = a.answer.msg // "Copied", why Insert did not work
	}
	return state
}

// The same microphone and waveform serve Rewrite and task follow-ups.
type cardVoiceState struct {
	CanSpeak, Recording, Heard, Motion bool
	SpeakKeys                          string
	Levels                             [session.Bars]float64
	Phase                              float64
	Wave                               func(time.Time) layout.Wave
}

func (a *app) cardVoice(recording bool) cardVoiceState {
	state := cardVoiceState{Recording: recording, Heard: !a.sess.HeardAt.IsZero(), Motion: a.overlayMotion(), Phase: a.overlayPhase(), Wave: a.overlayWave()}
	if recording {
		copySessionLevels(&state.Levels, a.sess.Levels)
	}
	return state
}

func (a *app) boxActions() rewriteBoxActions {
	return rewriteBoxActions{
		viewState: a.boxViewState,
		close:     a.boxCloseCard, escape: a.boxEscape, card: boxCardActions{a}, cardLocal: func() sessionOverlayLocal { return sessionOverlayLocal{Overlay: &a.ov.ui, Card: &a.answer.ui} }, cardMeasured: a.postSessionOverlayMeasurements, resize: a.resizeBox, endResize: a.endBoxResize, send: a.boxSendNow, speak: a.boxSpeak, drop: a.boxDrop, chooseImages: a.boxChooseImages, chooseFile: a.boxChooseFile,
		paste: a.boxPaste, pasteText: a.boxPasteTextAt, pasteClipboard: a.boxPasteClipboard,
		remove: a.boxRemoveImage, removeText: a.boxRemoveText, removeSelection: a.boxRemoveSelection, removeAutoImage: a.boxRemoveAutoImage, segmentChanged: a.boxSegmentChanged,
		dismissTip: a.dismissBoxTip,
		textChanged: func(text string) {
			if !a.box.open {
				return
			}
			a.box.text = text
			a.boxShare.store(a.boxTextContent(), a.box.images)
		},
		focused: func() { a.box.focusText = false },
		moved:   func() { a.post(a.boxDragged) },
	}
}

func (a *app) dismissBoxTip() {
	a.box.showTip = false
	if !a.prefs.Setup.RewriteBoxTipDismissed {
		a.updateSettings(func(s *settings.Settings) { s.Setup.RewriteBoxTipDismissed = true })
	}
	a.boxSync()
}

// boxSync shows, hides or refreshes the box's window. Main thread.
func (a *app) boxSync() {
	a.boxShare.store(a.boxTextContent(), a.box.images)
	a.boxShare.suppressAutomatic(a.box.selectionSuppressed, a.box.automaticImageSuppressed)
	// Insert pastes the answer: the card is out of the way meanwhile.
	// Another feature's card over the conversation has the screen until it closes.
	show := a.box.open && a.box.shown && !a.taskInFront() && !(a.answer.inserting && a.boxAnswered()) && !(a.answer.open && !a.boxAnswered())
	if !show {
		if a.box.win != nil && a.box.winShown {
			a.box.win.Hide()
		}
		a.box.winShown = false
		return
	}
	if !a.overlayNative() {
		return // tests: the state is enough
	}
	if a.box.win == nil {
		a.box.win, a.box.panel = a.newBoxWin(false), false
	}
	style := floatingVibrancyStyle(faceRadius(a.prefs.Overlay, ovAnswer, boxWinH), a.prefs.Overlay.Dark)
	if style != a.box.style {
		a.box.style = style
		a.box.win.SetVibrancyStyle(style)
	}
	a.box.win.Invalidate()
	if !a.box.winShown {
		a.box.area = a.overlayArea()
	}
	a.boxDragged() // a frame from a stale place would move it back
	if frame := a.boxFrame(); frame != a.box.frame {
		a.box.frame = frame
		a.box.win.SetContentBounds(frame)
	}
	if !a.box.winShown || a.box.raise {
		// The shortcut that opens the card or sends from it is a click on
		// it: above every window at once (cardFront), on the user's Space.
		a.boxPanel()
		a.box.front.raise(a.box.win)
		a.box.winShown, a.box.raise = true, false
	}
	a.box.front.settle(a.box.win, func() cardMay { return a.cardMayTake(a.box.target.PID) })
}

// newBoxWin creates the card's window: an ordinary one, or a panel.
func (a *app) newBoxWin(panel bool) boxWindow {
	options := cardWindowOptions(i18n.T("Rewrite"), boxWinW, boxWinH, nil)
	options.Panel = panel
	win := newBoxWindow(a.boxViewState, a.boxActions(), &a.box.ui, options)
	win.SetVisibleOnAllWorkspaces(true) // on the Space the user is on
	return win
}

// boxPanel makes the card a panel when its ordinary window is not on the
// user's Space: the user is in another app's full screen, where macOS
// shows no ordinary window of an app with a Dock icon, and VoxtNew taking
// the front with it (cardFront) would switch the user to a desktop. A
// panel shows over the full-screen app and takes the keyboard without
// activating VoxtNew, as the card did before it took the front (#4417).
// It floats: VoxtNew never comes in front with it, and at the windows'
// level the app in front would cover it. It stays a panel until the card
// closes. Main thread.
func (a *app) boxPanel() {
	if a.box.panel || a.box.win.IsOnActiveSpace() {
		return
	}
	a.box.win.Destroy()
	a.box.win, a.box.panel = a.newBoxWin(true), true
	a.box.front = cardFront{floats: true} // a new window starts above every window
	a.box.focusText = true                // its text box takes the typing
	a.box.win.SetVibrancyStyle(a.box.style)
	a.box.win.SetContentBounds(a.box.frame)
}

// boxConversing says whether the card shows the answer card's content:
// it holds an answer, or its session writes one.
func (a *app) boxConversing() bool {
	return a.boxAnswered() || a.boxWriting() || a.box.open && a.sess.ID != "" && a.sess.ID == a.boxSessionID() && a.writingAnswer()
}

// boxHoldsCard says whether the Rewrite card stands in for the answer
// card's window: the overlay keeps its state and shows no window.
func (a *app) boxHoldsCard(mode overlayMode) bool {
	return mode == ovAnswer && a.box.open && a.box.shown && a.boxConversing()
}

// boxCardView is the answer card's view state, for the card to draw.
func (a *app) boxCardView() *sessionCardViewState {
	if !a.boxConversing() {
		return nil
	}
	a.refreshSessionOverlay(time.Now())
	return a.ov.projection.view.Card
}

// boxCardActions are the answer card's actions as the Rewrite card uses
// them: its text is drawn natively, the overlay window's WebView is not
// this window's.
type boxCardActions struct{ *app }

func (boxCardActions) overlayTranscriptResult(*uiContext, sessionOverlayPreviewRequest) bool {
	return false
}

// boxWinW and boxWinH are the box window's size at the small card
// size; boxFaceH is its face's height, at every size.
const (
	boxFaceH         = 460
	boxWinW, boxWinH = 480 + 2*layout.Pad, boxFaceH + 2*layout.Pad
)

// boxFrame is where the box's window sits: where Rewrite's answer card
// opens, as wide as its card size, moved by as much as the user dragged
// it and kept on the screen, as the answer card is (overlayFrame).
func (a *app) boxFrame() mygo.Rectangle {
	w, h := a.boxFace()
	frame, area := layout.Frame(a.box.area, a.prefs.Overlay, w, h), a.box.area
	frame.X, frame.Y = frame.X+a.box.dragged.x, frame.Y+a.box.dragged.y
	if a.box.dragging {
		return frame // the user's place: back on the screen once it is let go
	}
	if a.box.resize.edges != 0 {
		return a.box.resize.resizedFrame(frame) // on the screen once let go
	}
	return a.pinnedFrame(frame, area)
}

// boxDragged keeps where the user dragged the card to (its face drags
// the window), as overlayDragged does for the answer card. Main thread.
func (a *app) boxDragged() {
	// A resize from the left or top edge moves the window itself.
	if a.box.win == nil || !a.box.winShown || a.box.resize.edges != 0 {
		return
	}
	bounds, moved, dragging := draggedBounds(a.box.win, a.box.frame, a.box.dragging, a.box.area)
	a.box.dragging = dragging
	if moved {
		a.boxDraggedTo(bounds)
	}
}

// boxDraggedTo keeps the card's window at bounds, on the display it was
// dragged to: a change of card size or a follow-up leaves it there.
func (a *app) boxDraggedTo(bounds mygo.Rectangle) {
	if bounds.X == a.box.frame.X && bounds.Y == a.box.frame.Y {
		return // boxSync's own move
	}
	area := ovTestArea
	if a.overlayNative() {
		area = mygo.Screen.DisplayMatching(bounds).WorkArea
	}
	display := area != a.box.area
	a.box.area, a.slotPin = area, nil
	w, h := a.boxFace()
	anchor := layout.Frame(area, a.prefs.Overlay, w, h)
	a.box.dragged.x, a.box.dragged.y = bounds.X-anchor.X, bounds.Y-anchor.Y
	a.box.frame.X, a.box.frame.Y = bounds.X, bounds.Y
	a.ov.dragged = a.box.dragged
	a.saveCardDrag()
	if display {
		a.boxSync() // the Fill size is as wide as this display
	}
}

// boxFaceWidth is the card's width.
func (a *app) boxFaceWidth() int {
	w, _ := a.boxFace()
	return w
}

// boxFace is the card's size: the one being dragged to, the one the user
// gave Rewrite's card, or Rewrite's card size.
func (a *app) boxFace() (int, int) {
	if a.box.resize.edges != 0 {
		return a.box.resize.frame.W, a.box.resize.frame.H
	}
	if frame := a.prefs.Features.CardFrames[string(store.KindRewrite)]; frame.W > 0 && frame.H > 0 {
		minW, minH := rewriteCardWindow{a}.minFace()
		return fitFace(frame, minW, minH, a.box.area, a.prefs.Overlay.Margin)
	}
	return a.boxSizeW(), boxFaceH
}

// boxSizeW is the width of Rewrite's card size.
func (a *app) boxSizeW() int {
	return layout.CardSizes[a.prefs.Features.CardSize(string(store.KindRewrite))].Width(a.box.area, a.prefs.Overlay.Margin)
}

// closeBoxWindow destroys the window (quit).
func (a *app) closeBoxWindow() {
	if a.box.win != nil {
		a.box.win.Destroy()
		a.box.win = nil
	}
}

// boxIdle: the Rewrite card waits for a new session's first instruction,
// with nothing asked or answered yet.
func (a *app) boxIdle() bool {
	b := &a.box
	return b.open && b.session == "" && b.sending == "" && b.instruction == "" && !a.boxAnswered()
}

// boxSpeak records the next instruction: the answer's follow-up, or an
// idle card's first.
func (a *app) boxSpeak() {
	if a.boxIdle() {
		a.openBox(a.box.target, session.StartRequest{Kind: store.KindRewrite})
		return
	}
	a.followUpAnswer("")
}

// boxSendNow is Send: what is typed in an idle card is its first
// instruction.
func (a *app) boxSendNow() {
	if typed := strings.TrimSpace(a.boxTextContent()); a.boxIdle() && typed != "" {
		a.box.instruction, a.box.text, a.box.textSegments = typed, "", nil
	}
	a.boxSend()
}

// boxPlaceholder is the box's text box's: beside the voice, "Or type
// here"; once the voice heard nothing (quiet), what to type.
func boxPlaceholder(quiet bool, selection string) string {
	switch {
	case !quiet:
		return i18n.T("Or type here")
	case selection != "":
		return i18n.T("Type what to do with the selected text")
	}
	return i18n.T("Type what to do")
}
