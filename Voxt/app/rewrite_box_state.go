package main

import (
	"bytes"
	"cmp"
	"math"
	"slices"
	"strings"
	"time"

	"github.com/egoist/mygo"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/overlay/layout"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// boxVoiceLine is the recognised instruction, live or kept for a resend.
func (a *app) boxVoiceLine() string {
	if a.box.held == "" {
		return a.boxLiveLine()
	}
	live := ""
	if a.boxHearing() {
		live = a.boxLiveLine()
	}
	return strings.TrimSpace(a.box.held + "\n" + live)
}

// boxLiveLine is boxVoiceLine without what was said before (box.held).
func (a *app) boxLiveLine() string {
	b := &a.box
	if a.sess.ID != "" && (a.sess.ID == b.session || a.sess.ID == a.boxDictationID) && a.sess.State.Live() {
		switch {
		case a.sess.Polishing, a.sess.State == session.Recognizing && a.sess.Partial == "":
			return i18n.T("Cleaning up") // what was heard shows above it until then
		case a.sess.State == session.Recording, a.sess.State == session.Recognizing:
			return a.sess.Partial // the live text stays while the last of it is recognised (VX-141)
		case a.sess.Spoken != "":
			return a.sess.Spoken // the model works: what it was asked stays
		}
	}
	return b.instruction
}

// boxVoiceLive says whether the composer shows what is being said: the
// card's recording, until what was heard is recognised and polished; also
// what waits to be sent, and what a send that failed asked for.
func (a *app) boxVoiceLive() bool {
	return a.box.held != "" || a.boxHearing() || a.box.instruction != "" && a.boxSessionID() == ""
}

// boxHearing is boxVoiceLive without what was said before (box.held).
func (a *app) boxHearing() bool {
	b := &a.box
	if a.sess.ID == "" || (a.sess.ID != b.session && a.sess.ID != a.boxDictationID) || !a.sess.State.Live() {
		return false
	}
	return a.sess.Polishing || a.sess.State == session.Recording || a.sess.State == session.Recognizing
}

// boxVoiceASR is the level predicate: speech waiting to be sent and Polishing
// (the LLM cleanup after recognition) are coverable though boxVoiceLive shows them.
func (a *app) boxVoiceASR() bool {
	return !a.sess.Polishing && a.boxHearing()
}

// boxSubtitle is the line under the header: why the last send did not
// work, else nothing (the composer's field says what to do, the
// answer's place that it is being written).
func (a *app) boxSubtitle() string {
	return a.box.err
}

func (a *app) boxViewState() rewriteBoxViewState {
	box := &a.box
	// A selection read through the copy fallback is still the selection,
	// not the clipboard's content: one label for both.
	selectionSource := i18n.T("Selected text")
	thumbnails := slices.Clone(box.thumbs)
	imageInfo := slices.Clone(box.imageInfo)
	if box.sent == nil && !box.automaticImageSuppressed && len(thumbnails) == 0 && a.sess.ID != "" && a.sess.ID == a.boxSessionID() && len(a.sess.ImagePreview) > 0 {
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
	for len(imageInfo) < len(thumbnails) {
		imageInfo = append(imageInfo, boxImageInfo{})
	}
	selection := a.boxSelection()
	resendReview := box.sending != "" && box.shown && a.sess.ID == box.sending && a.sess.ImagePreviewKind == "window" && len(a.sess.ImagePreview) > 0
	recording := a.sess.ID != "" && (a.sess.ID == box.session || a.sess.ID == a.boxDictationID) && a.sess.State == session.Recording
	state := rewriteBoxViewState{
		Sessions:  a.taskSessionChips(false),
		Selection: selection, Conversation: a.boxConversing(), SelectionBlock: newBoxTextSegment(selection, selectionSource, true), Text: box.text, TextSegments: slices.Clone(box.textSegments),
		Thumbnails: thumbnails, ImageInfo: imageInfo, ManualImages: len(box.images), VoiceLine: a.boxVoiceLine(), EditorPlaceholder: boxPlaceholder(box.quiet, selection), Subtitle: a.boxSubtitle(), VoiceLive: a.boxVoiceLive(), SubtitleError: box.err != "",
		CanSend:   resendReview || box.sending == "" && (box.session != "" && a.sess.ID == box.session && (a.sess.State == session.Recording || a.sess.State == session.Recognizing) || box.session == "" && box.instruction != ""),
		FocusText: box.focusText, TakeClipboard: box.clip.wanted && (box.session == "" || a.sess.ID == box.session && !(a.sess.State.Live() && a.sess.ReadingSelection)),
		cardVoiceState: a.cardVoice(recording), EnterSends: !recording || a.prefs.Features.ReturnFinishes,
		Radius: faceRadius(a.prefs.Overlay, ovAnswer, boxWinH), Alpha: layout.FaceAlpha(a.prefs.Overlay.Opacity), Palette: a.prefs.Appearance.Palette, CardTint: a.prefs.Appearance.CardTint, ReadingFont: settings.ResolveFont(a.prefs.Appearance.Font), DarkFace: a.prefs.Overlay.Dark, BlackFace: a.prefs.Appearance.Theme == settings.ThemeBlack,
		scale: a.prefs.Appearance.Scale,
	}
	state.FaceWidth, state.FaceHeight = a.boxFace()
	state.Sized = box.resize.edges&(cardEdgeTop|cardEdgeBottom) != 0 || a.prefs.Features.CardFrames[string(store.KindRewrite)].H > 0
	state.TurnsMax = float32(max(layout.CardLimit(a.box.area.Height)-layout.CardChrome, cardBodyLeast))
	id := a.boxSessionID()
	card := a.cardSnapshot()
	state.Stoppable = id != "" && card.ID == id && card.State == session.Composing
	state.CanInterrupt = a.boxCanInterrupt() || recording && a.boxSent()
	state.CanSend = state.CanSend || box.held != ""
	state.CanSwitch = id != "" && a.sess.ID == id && a.modeHotkeyGeneration() != 0
	state.CanRetry = a.box.failed && a.box.instruction != "" && !a.sess.State.Live()
	state.SelectionAppName = cmp.Or(a.box.source.Name, a.box.target.Name)
	if state.Conversation {
		state.Card, state.CardSessionID, state.CardWidth = a.boxCardView(), cmp.Or(id, a.answer.id), state.FaceWidth
	}
	state.Whole = a.boxWhole()
	for i, info := range state.ImageInfo { // pages whose card is gone show as pictures
		if info.File != 0 && !slices.ContainsFunc(box.textSegments, func(s boxTextSegment) bool { return s.ID == info.File }) {
			state.ImageInfo[i].File = 0
		}
	}
	if a.boxSent() { // the sent turn shows them: the composer is empty again
		state.Selection, state.SelectionBlock = "", boxTextSegment{}
		if !state.VoiceLive { // else the next instruction is being said (boxAskNext)
			state.VoiceLine = ""
		}
	}
	if (a.boxAnswered() && box.instruction == "" || a.boxIdle()) && !a.sess.State.Live() && (strings.TrimSpace(a.boxTextContent()) != "" || len(box.images) > 0) {
		state.CanSend = true // a typed follow-up, or a new session's first instruction
	}
	// The microphone asks for the next instruction by voice as the first
	// one was asked; the Rewrite shortcut does the same.
	state.CanSpeak = (a.boxAnswered() || a.boxIdle()) && !a.sess.State.Live()
	if keys := a.prefs.Features.Rewrite.Hotkeys; len(keys) > 0 {
		state.SpeakKeys = tipKeys(keys[0].Keys)
	}
	if a.notice != nil {
		notice := buildSessionNoticeViewState(i18n.CurrentTranslator(), *a.notice)
		state.Subtitle, state.SubtitleError = notice.Text, !a.notice.ok && !a.notice.info
		state.NoticeAction, state.NoticeActionLabel = notice.Action, notice.ActionLabel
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
	slot, last := a.slot, a.box.last
	return rewriteBoxActions{
		current:   func() bool { return a.box.open && a.slot == slot && a.box.last == last },
		viewState: a.boxViewState,
		close:     a.boxCloseCard, escape: a.boxEscape, card: boxCardActions{a}, cardLocal: func() sessionOverlayLocal { return sessionOverlayLocal{Overlay: &a.ov.ui, Card: &a.answer.ui} }, cardMeasured: a.postSessionOverlayMeasurements, resize: a.resizeBox, endResize: a.endBoxResize, send: a.boxSendNow, stop: a.boxStop, micOff: a.boxMicOff, switchMode: a.switchNext, speak: a.boxSpeak, addFiles: func(files []string) { a.post(func() { a.boxAddFiles(files, false) }) }, chooseFile: a.boxChooseFile,
		paste: a.boxPaste, takeClipboard: func(svc uiServices) { a.post(func() { a.boxTakeClipboard(svc) }) }, pasteText: a.boxPasteTextAt, pasteClipboard: a.boxPasteClipboard,
		remove: a.boxRemoveImage, removeText: a.boxRemoveText, removeSelection: a.boxRemoveSelection, resetPlace: a.resetVoicePlace, removeAutoImage: a.boxRemoveAutoImage, segmentChanged: a.boxSegmentChanged,
		fit: a.boxFit, drawn: a.syncBoxMaterial,
		textChanged: func(text string) {
			if !a.box.open || a.slot != slot || a.box.last != last {
				return
			}
			a.box.text = text
			a.boxStoreShare()
		},
		focused: func() { a.box.focusText = false },
		moved:   func() { a.post(a.boxDragged) },
	}
}

func (a *app) syncBoxMaterial() {
	if a.box.win == nil {
		return
	}
	w, h := a.boxFace()
	style := a.box.ui.face.material(floatingVibrancyStyle(faceRadius(a.prefs.Overlay, ovAnswer, boxWinH), a.prefs.Overlay.Dark), w, h)
	if style != a.box.style {
		a.box.style = style
		a.box.win.SetVibrancyStyle(style)
	}
}

// boxSync shows, hides or refreshes the box's window. Main thread.
func (a *app) boxSync() {
	a.boxStoreShare()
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
	reveal := a.ov.visible && !a.box.winShown && a.overlayMotion() // it takes the overlay's place
	if !a.guestBesideBox() {
		a.overlayGivesPlace(reveal)
	}
	if a.box.win == nil {
		a.box.win, a.box.panel = a.newBoxWin(false), false
	}
	a.syncBoxMaterial()
	a.box.win.Invalidate()
	if !a.box.winShown {
		a.box.area = a.overlayArea()
	}
	a.boxDragged() // a frame from a stale place would move it back
	scale := a.prefs.Appearance.Scale
	if frame := a.boxFrame(); frame != a.box.frame || scale != a.box.scale {
		a.box.frame, a.box.scale = frame, scale
		a.box.win.SetContentBounds(scaledCardFrame(frame, scale))
	}
	if !a.box.winShown || a.box.raise {
		// The shortcut that opens the card or sends from it is a click on
		// it: above every window at once (cardFront), on the user's Space.
		a.boxPanel()
		win := a.box.win
		if reveal {
			win.SetOpacity(0)
		}
		a.box.front.raise(win)
		a.box.winShown, a.box.raise = true, false
		if reveal {
			a.fadeSteps(panelFade, func(part float64) {
				if a.box.win == win && a.box.winShown {
					win.SetOpacity(part)
				}
			})
		}
	}
	a.boxWatchSelection()
	if a.boxVoiceASR() {
		// Chenyang 1798696633.378129: only this window's own voice/ASR
		// keeps Rewrite above other windows. The answer, its LLM output and
		// the wait to send stay coverable; another feature's voice must not
		// lift this card. A fresh ASR restores the level through the same
		// state test, and stale callbacks cannot lower a new recording.
		a.box.front.floatASR(a.box.win)
		a.box.front.settleASR(a.box.win, func() cardMay { return a.cardMayTake(a.box.target.PID) })
	} else {
		a.box.front.settle(a.box.win, func() cardMay { return a.cardMayTake(a.box.target.PID) })
		if !a.box.front.waiting && !a.box.front.lowered && !a.box.front.floats {
			// float during voice clears waiting; the next non-voice sync
			// must still finish lowering an ordinary window.
			a.box.front.lower(a.box.win)
		}
	}
}

// newBoxWin creates the card's window: an ordinary one, or a panel.
func (a *app) newBoxWin(panel bool) boxWindow {
	options := cardWindowOptions(i18n.T("Rewrite"), boxWinW, boxWinH, nil)
	scaled := scaledCardFrame(mygo.Rectangle{Width: boxWinW, Height: boxWinH}, a.prefs.Appearance.Scale)
	options.Width, options.Height = scaled.Width, scaled.Height
	options.Panel = panel
	last := &boxLast{}
	a.box.last = last
	win := newBoxWindow(func() (rewriteBoxViewState, *rewriteBoxLocalUI) {
		if last.closing {
			return last.state, &last.ui
		}
		return a.boxViewState(), &a.box.ui
	}, a.boxActions, options)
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
	a.box.win.SetContentBounds(scaledCardFrame(a.box.frame, a.prefs.Appearance.Scale))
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
	boxFaceMinH      = 120
	boxRestH         = 400 // before there is much in it: a low composer under empty room
	boxFaceMaxH      = 640
	boxWinW, boxWinH = 480 + 2*layout.Pad, boxFaceH + 2*layout.Pad
)

// boxFrame is where the box's window sits: at the voice panel's place, as
// the answer card is (overlayFrame). The result's left edge follows the same
// shared rule as the other cards.
func (a *app) boxFrame() mygo.Rectangle {
	w, h := a.boxFace()
	sizeKey := ""
	if a.box.resize.edges != 0 {
		sizeKey = a.box.resize.key // an active box resize always owns its frame
	}
	return a.cardWindowFrame(cardPlacement{
		area: a.box.area, mode: ovAnswer, previousMode: ovAnswer,
		width: w, height: h, shown: a.box.shown,
		previousWidth: a.box.frame.Width - 2*layout.Pad, previousFrame: a.box.frame,
		resize: a.box.resize, sizeKey: sizeKey,
		sessionID: a.ov.projection.view.SessionID,
	})
}

// boxDragged keeps where the user dragged the card to (its face drags
// the window), as overlayDragged does for the answer card. Main thread.
func (a *app) boxDragged() {
	// A resize from the left or top edge moves the window itself.
	if a.box.win == nil || !a.box.winShown || a.box.resize.edges != 0 {
		return
	}
	a.cardDragged(a.box.win, a.box.frame, a.box.area, a.boxDraggedTo)
}

// boxDraggedTo keeps the card's window at bounds, on the display it was
// dragged to: a change of card size or a follow-up leaves it there.
func (a *app) boxDraggedTo(bounds mygo.Rectangle) {
	if bounds.X == a.box.frame.X && bounds.Y == a.box.frame.Y {
		return // boxSync's own move
	}
	if a.holdCard(bounds, &a.box.frame, &a.box.area) {
		a.boxSync() // the Fill size is as wide as this display
	}
}

// boxFace is the card's size: the one being dragged to, or boxSizeW and the
// height the user gave it, else its content's.
func (a *app) boxFace() (int, int) {
	w := a.boxSizeW()
	if a.box.resize.edges != 0 {
		w = a.box.resize.frame.W
	}
	if a.prefs.Features.SessionsOn && a.box.resize.edges == 0 {
		w = a.sessionWidth(a.box.area)
	}
	// The face is in card units, the area in the screen's (Appearance.Scale).
	area, scale := a.box.area, a.prefs.Appearance.Scale
	area.Width, area.Height = cardUnits(area.Width, scale), cardUnits(area.Height, scale)
	h := a.boxFitHeight()
	if a.box.resize.edges&(cardEdgeTop|cardEdgeBottom) != 0 {
		h = max(min(a.box.resize.frame.H, a.boxResizeRoom()), a.boxLeastHeight())
	} else if a.sharedSessionFace() {
		h = max(a.sessionHeight(a.box.area), a.boxLeastHeight())
	} else if saved := a.prefs.Features.CardFrames[string(store.KindRewrite)].H; saved > 0 {
		_, h = layout.FitFace(0, saved, 0, a.boxLeastHeight(), area, a.prefs.Overlay.Margin)
	}
	return fitSessionFace(w, h, area)
}

// boxFitHeight is the face's height: what its content asks for (boxFit),
// from boxRestH up to what the screen leaves, boxFaceMaxH at most.
func (a *app) boxFitHeight() int {
	most := min(boxFaceMaxH, cardUnits(a.voiceRoom(a.box.area), a.prefs.Appearance.Scale)-layout.Pad)
	return min(max(a.box.fitH, boxRestH), max(most, boxFaceMinH))
}

// boxLeastHeight is the lowest the user can make the face: with what is in
// it now, Close, the microphone and Send stay in view.
func (a *app) boxLeastHeight() int { return max(boxFaceMinH, a.box.leastH) }

// boxFit takes the face's height its content asks for and the least it
// needs, as the view measured them (boxFitMeasure), and fits the window.
func (a *app) boxFit(h, least float32) {
	a.post(func() {
		want, low := int(math.Ceil(float64(h))), int(math.Ceil(float64(least)))
		if want == a.box.fitH && low == a.box.leastH || !a.box.open {
			return
		}
		a.box.fitH, a.box.leastH = want, low
		a.boxSync()
	})
}

// boxSizeW is the width the card shares with Transcribe and Translate, or
// that of Rewrite's card size.
func (a *app) boxSizeW() int {
	kind := string(store.KindRewrite)
	_, picked := a.prefs.Features.CardSizes[kind]
	frame := a.cardFrame(kind)
	if !picked && frame.W == 0 {
		// A never-dragged preview opens at LinesW with either live-text layout.
		// Keep that default instead of growing to CardLongW later.
		frame.W = layout.LinesW
	}
	card := sessionCardViewState{
		Kind: kind, SizeStep: a.prefs.Features.CardSize(kind), Frame: frame,
	}
	return sessionCardConfiguredWidth(&card, a.box.area, a.prefs.Overlay.Margin)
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
	if a.boxKeptSpeech() != "" {
		a.boxSayMore("")
		return
	}
	if a.boxIdle() {
		a.openBox(a.box.target, session.StartRequest{Kind: store.KindRewrite, Selection: a.boxSelection()})
		return
	}
	a.followUpAnswer("")
}

// boxSendNow is Send: what is typed in an idle card is its first
// instruction.
func (a *app) boxSendNow() {
	if a.sess.ID != "" && a.sess.ID == a.boxDictationID && !a.boxDictationAsk && a.sess.State == session.Recording {
		a.stopSession()
		return
	}
	if a.boxPending == 0 && a.boxIdle() && a.box.held == "" && (strings.TrimSpace(a.boxTextContent()) != "" || len(a.box.images) > 0) {
		a.box.instruction = a.boxTakeInput()
	}
	a.boxSend()
}

// boxPlaceholder is the box's text box's: one field for speaking and
// typing; once the voice heard nothing (quiet), what to type.
func boxPlaceholder(quiet bool, selection string) string {
	switch {
	case !quiet:
		return i18n.T("Ask Voxt…")
	case selection != "":
		return i18n.T("Type what to do with the selected text")
	}
	return i18n.T("Type what to do")
}
