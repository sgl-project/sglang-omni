package main

// Rewrite's card with the input box (rewrite_box_view.go draws it): the
// Rewrite shortcut starts the microphone and opens the card together.
// The text selected at the press shows in it as the input; while the
// card records, the user can type more text and paste or drop up to
// boxMaxImages pictures. The shortcut again (or Enter) finishes the
// recording and sends: the selected text, then the typed text and the
// pictures, then the spoken instruction, in one Rewrite request
// (session StartRequest.Box; the box's content reaches the session
// through Config.BoxInput, encoded once when each picture was pasted,
// so a send again has the same bytes). Esc closes the card without
// sending. Nothing selected, typed or pasted: the request is the speech
// alone, as before.
//
// The card's window is an ordinary window (cardWindowOptions), as any
// app's: each press of the Rewrite shortcut on it is a click on it, so it
// shows above every window at once and VoxtNew comes in front with it
// once the selection is read (cardFront); the user drags it by its
// margins, a window manager moves it, and it stays above the user's next
// app, whose selected text it quotes (rewrite_box_quote.go).
// Closing it gives the front back to the app the user was in
// (giveFrontBack); an insert activates that app first (deliver).
// Over another app's full screen, where macOS shows no ordinary window of
// an app with a Dock icon and VoxtNew taking the front would switch the
// user to a desktop, the card is a panel instead (boxPanel): it shows
// there and takes the keyboard without activating VoxtNew.
//
// A send that fails (a model that takes no images refuses them) brings
// the card back with the error and everything kept: Enter sends again
// with the same instruction (StartRequest.Text).

import (
	"bytes"
	"slices"
	"strings"

	"github.com/egoist/mygo"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// boxMaxImages is how many pictures the box holds (and one request
// sends); the wish wall asked for few, not a gallery.
const boxMaxImages = 4

// rewriteBox is the input box's state (rewrite_box_view.go draws it).
type rewriteBox struct {
	open, shown bool // shown: the window shows
	clip        boxClip
	area        mygo.Rectangle // the screen the window opened on
	frame       mygo.Rectangle
	scale       float64
	target      proto.App // the app in front when the box opened
	// raise brings the window in front at the next boxSync: each press of
	// the Rewrite shortcut on the card (it opens it, sends, asks in it)
	// is a click on it. front is how it takes the front (cardFront).
	raise bool
	front cardFront
	// session is the recording session's id ("" when it ended); sending
	// a resend's after a failure.
	session, sending string
	// unsent is the session the stop square withdrew before its answer had
	// a word (boxStop): it ends as a failure would, nothing dropped.
	unsent string
	// failed: the last send failed (boxEnded); the header's Try again
	// sends it again.
	failed bool
	// typedFollowUp marks a session that cleared the editor when its
	// typed follow-up started, so boxKeep keeps only edits after that.
	typedFollowUp bool
	// sentText is the text of the turn being answered, once the editor
	// holds the next one; interrupting says that the next one waits for
	// this turn to stop (boxInterrupt).
	sentText     string
	interrupting bool
	// selection is the text selected when the shortcut fired (the
	// session reads it; the box shows it).
	selection string
	// source is the app the selection was made in when that is not target;
	// looked the text last found selected (boxWatchSelection), watching
	// says a look is due.
	source            proto.App
	looked            string
	watching          bool
	text              string
	textSegments      []boxTextSegment
	nextTextID        int
	textSegmentsDirty bool
	textCache         string
	cachedEditor      string
	textCacheValid    bool
	// images are the box's pictures (JPEGs), thumbs their decoded
	// bitmaps; limit: one over boxMaxImages was refused.
	images    [][]byte
	thumbs    []*boxBitmap
	imageInfo []boxImageInfo
	held      string      // said and polished, waiting to be sent
	sayMore   bool        // the shortcut was pressed while it was being polished
	next      boxPictures // added while the turn that took images is answered
	limit     bool
	// autoImage caches the clipboard/window preview's decoded bitmap.
	autoImage                []byte
	autoKind                 string
	autoThumb                *boxBitmap
	autoInfo                 boxImageInfo
	selectionSuppressed      bool
	automaticImageSuppressed bool
	// instruction is the recognised spoken instruction, kept so a send
	// that failed can go again with Enter.
	instruction string
	// err is a line the box shows: the send's failure, a picture that
	// would not read.
	err string
	// focusText: the text box takes the focus on show; winShown: the
	// window is on screen (native only).
	focusText bool
	// quiet: its voice session ended with nothing said; it waits for a
	// typed instruction.
	quiet    bool
	showTip  bool
	win      boxWindow
	winShown bool
	panel    bool // win is a panel, over another app's full screen (boxPanel)
	style    mygo.VibrancyStyle
	ui       rewriteBoxLocalUI
	resize   cardResize // a resize from the card's edges in progress
	fitH     int        // the face's height its content asks for; 0 until it is drawn
	last     *boxLast   // what win shows while it closes
}

// rewriteBoxViewState is the input box's display state.
type rewriteBoxViewState struct {
	cardVoiceState
	Selection string
	// Conversation: the card holds an answer, or one is being written:
	// the answer card's content shows above the text box (wall 122).
	Conversation  bool
	Card          *sessionCardViewState
	Sessions      []sessionChipViewState // the session row (#4005)
	CardSessionID string
	CardWidth     int
	FaceWidth     int // the face's width: the voice line's under the text box
	FaceHeight    int
	TurnsMax      float32 // the turns' height at most: past it they scroll
	Stoppable     bool    // the card's send is answered: the stop square (boxStop)
	CanInterrupt  bool    // text waits while an answer is written: Send stops it first
	CanSwitch     bool    // its recording can switch feature: the header's icon is Tab
	CanRetry      bool    // the last send failed: the header's Try again
	// SelectionAppName is the app the selection is from ("": not known,
	// the quote says "Selected text").
	SelectionAppName                string
	SelectionBlock                  boxTextSegment
	Text                            string
	TextSegments                    []boxTextSegment
	Thumbnails                      []*boxBitmap
	ImageInfo                       []boxImageInfo
	ManualImages                    int
	VoiceLine                       string
	VoiceLive                       bool // VoiceLine is what is being said: it shows under the composer's field
	EditorPlaceholder               string
	Subtitle                        string
	SubtitleError                   bool
	NoticeAction, NoticeActionLabel string
	CanSend                         bool
	EnterSends                      bool // Enter sends: not while it records with Settings › Shortcuts' Return switch off
	Limit                           bool
	FocusText                       bool
	TakeClipboard                   bool // the card has just opened: what was copied goes in (boxTakeClipboard)
	ShowTip                         bool
	Radius                          float32
	Alpha                           float32
	Palette, CardTint, ReadingFont  string
	DarkFace                        bool // note (luojiaxuan): settings.Overlay.Dark
	BlackFace                       bool // settings.Appearance.Theme == black
	scale                           float64
}

// rewriteBoxActions are the input box's user intents.
type rewriteBoxActions struct {
	current      func() bool
	viewState    func() rewriteBoxViewState
	close        func()
	escape       func()
	card         sessionOverlayActions // the answer card's, for the blocks drawn here
	cardLocal    func() sessionOverlayLocal
	cardMeasured func([]sessionOverlayMeasurement)
	resize       func(edges uint8, dx, dy float32)
	endResize    func()

	send            func()
	stop            func() // the stop square (boxStop)
	micOff          func() // ends the recording, and sends nothing
	switchMode      func() // the header's icon: Tab (switchNext)
	speak           func()
	drawn           func() // after each drawing
	drop            func([]string)
	chooseImages    func()
	chooseFile      func()
	paste           func(uiServices) bool
	takeClipboard   func(uiServices)
	pasteText       func(int, string, int, int) bool
	pasteClipboard  func(uiServices, int, int, int)
	remove          func(int)
	removeText      func(int)
	removeSelection func()
	resetPlace      func()
	removeAutoImage func()
	textChanged     func(string)
	segmentChanged  func(int, string)
	dismissTip      func()
	focused         func()
	moved           func()        // the user dragged the window
	fit             func(float32) // the face's height its content asks for (boxFit)
}

// boxWindow is the box's panel as boxSync and closeBoxWindow use it
// (*mygo.Window; a fake in tests, so a close's hide is observable).
type boxWindow interface {
	Invalidate()
	SetContentBounds(mygo.Rectangle)
	draggedWindow // ContentBounds, and NativeHandle for draggedBounds
	SetAlwaysOnTop(bool)
	SetVisibleOnAllWorkspaces(bool)
	ShowInactive()
	Focus()
	Hide()
	Destroy()
	SetVibrancyStyle(mygo.VibrancyStyle)
	SetOpacity(float64)
	SetIgnoreMouseEvents(bool)
	IsOnActiveSpace() bool
	IsFocused() bool
}

// openBox opens the input box and starts the microphone with it (the
// Rewrite shortcut): the card shows what the session reads and hears,
// the typed text and the pictures going with it when the recording is
// stopped. A box that stayed open (a send failed) keeps its content.
func (a *app) openBox(target proto.App, req session.StartRequest) bool {
	req.Box = true
	if !a.sess.State.Live() {
		a.boxShare.clearReview()
	}
	id, n := a.startSessionID(req)
	if n != nil || id == "" {
		return false // the notice says what is missing
	}
	a.showBox(target, id)
	return true
}

// showBox shows the box for its session id.
func (a *app) showBox(target proto.App, id string) {
	if !a.box.open {
		a.box = rewriteBox{showTip: !a.prefs.Setup.RewriteBoxTipDismissed && a.prefs.Setup.RewriteBoxOpens < 3}
		a.box.clip.wanted = true
		a.restoreAskDraft()
		if a.prefs.Setup.RewriteBoxOpens < 3 {
			a.updateSettings(func(s *settings.Settings) {
				if s.Setup.RewriteBoxOpens < 3 {
					s.Setup.RewriteBoxOpens++
				}
			})
		}
	}
	a.box.open, a.box.shown, a.box.err, a.box.raise = true, true, "", true
	a.box.target, a.box.session = target, id
	a.box.sending, a.box.instruction, a.box.selection = "", "", ""
	a.box.selectionSuppressed, a.box.automaticImageSuppressed = false, false
	a.box.typedFollowUp, a.box.ui.face = false, sheetFace{}
	a.box.focusText = true
	a.box.source, a.box.looked = proto.App{}, ""
	a.boxSync()
}

// closeBox closes the box and drops its content: the session running is
// cancelled. An answer moved to the background (wall 116) is no longer
// the box's to cancel.
func (a *app) closeBox() {
	if id := a.boxSessionID(); id != "" && id != a.bgID && a.sess.State.Live() && a.sess.ID == id {
		a.cancelSession()
	}
	a.cancelBoxDictation()
	a.rememberAskDraft()
	a.dropBox()
	a.boxSync()
}

// cancelBoxDictation ends the dictation into the box as the box goes: with
// nothing on screen the microphone stayed on.
func (a *app) cancelBoxDictation() {
	if a.boxDictationID != "" && a.sess.ID == a.boxDictationID {
		a.cancelSession()
	}
}

// boxCloseCard is the card's Close button (and its window's close): the
// answer it holds closes with it.
func (a *app) boxCloseCard() {
	defer a.giveFrontBack(a.box.target.PID)()
	answered := a.boxAnswered()
	a.closeBox()
	if answered {
		a.closeAnswer()
	}
}

// boxStop is the card's stop square while its answer is written: with
// some of it written the answer stops there and the card keeps it
// (stopLLM); before a word the request is withdrawn and the card comes
// back as it was sent, to change and send again (boxEnded).
func (a *app) boxStop() {
	id, s := a.boxSessionID(), a.cardSnapshot() // a dictation into the card puts its answer in the background
	switch {
	case id == "" || s.ID != id || s.State != session.Composing:
	case s.CanStop():
		a.stopLLM()
	default:
		a.box.unsent = id
		a.cancelCardSession()
	}
}

// boxEscape is Esc in the card: a follow-up on its way is cancelled and
// the card keeps its answer; otherwise the card closes.
func (a *app) boxEscape() {
	if id := a.boxSessionID(); a.boxAnswered() && id != "" && a.sess.ID == id && a.sess.State.Live() {
		a.cancelSession()
		return
	}
	a.boxCloseCard()
}

// boxAnswered says whether the card holds a Rewrite answer, or the
// answer its follow-up changes (a translation's too): it then shows the
// conversation, and what is typed is a follow-up.
func (a *app) boxAnswered() bool {
	return a.box.open && a.answer.open && (a.answer.kind == store.KindRewrite || a.followUp != "" && a.followUp == a.answer.id)
}

// boxKeep keeps the card open for its answer once a session of its ends:
// the sent input is emptied, but text changed during that send stays for
// the next follow-up.
func (a *app) boxKeep() {
	keepText := a.box.typedFollowUp
	text, textSegments, nextTextID := a.box.text, a.box.textSegments, a.box.nextTextID
	held := a.box.held
	next, converting := a.box.next, keepText && a.boxPending > 0
	win, winShown, panel, style, area, frame, ui := a.box.win, a.box.winShown, a.box.panel, a.box.style, a.box.area, a.box.frame, a.box.ui
	target, front, looked := a.box.target, a.box.front, a.box.looked
	ui.segmentText = nil // Segment IDs restart with the emptied input.
	a.box = rewriteBox{open: true, shown: true, target: target, focusText: true, win: win, winShown: winShown, panel: panel, style: style, area: area, frame: frame, front: front, looked: looked, ui: ui, last: a.box.last,
		images: next.images, thumbs: next.thumbs, imageInfo: next.info}
	if keepText {
		a.box.text, a.box.textSegments, a.box.nextTextID = text, textSegments, nextTextID
		a.box.textSegmentsDirty, a.box.held = true, held
	}
	a.boxShare.reset()
	a.boxShare.suppressAutomatic(false, false)
	if !converting { // else a picture for the next turn is on its way
		a.boxGen++
		a.boxSendQueued = false
	}
}

// dropBox drops the box's state, closing the window first: zeroing win
// before boxSync ran would strand the panel on screen, unreachable.
func (a *app) dropBox() {
	if !a.foldBoxWindow() {
		a.closeBoxWindow()
	}
	a.box = rewriteBox{}
	a.boxShare.reset()
	a.boxShare.suppressAutomatic(false, false)
	a.boxGen++
	// A send queued behind a picture's conversion dies with the box: an
	// old life's conversion landing later must not send the new life.
	a.boxSendQueued = false
}

// boxShortcutStop is the Rewrite shortcut pressed again while the card
// records: like a click on the card, it brings the card in front of the
// windows over it; the recording ends, and what was said waits to be sent.
func (a *app) boxShortcutStop(front proto.App) {
	a.box.raise = true
	if !a.box.selectionSuppressed && !isSelf(front) {
		a.closeLangMenu()
		a.mgr.StopIn(a.sess.ID, front) // what is selected there now goes along
	} else {
		a.stopSession()
	}
	a.boxSync()
}

// boxSayMore is the shortcut once more, before what was said is sent: what
// is said now goes after it.
func (a *app) boxSayMore(hold string) {
	req := session.StartRequest{Kind: store.KindRewrite, Box: true, Target: a.box.target, HoldBinding: hold, Said: a.box.held, Selection: a.box.selection}
	if a.boxAnswered() {
		a.followUp = a.answer.id
		req.Previous, req.Conversation, req.Images = a.answer.turns, a.answer.conv, a.answer.images
	}
	if id, n := a.startSessionID(req); n == nil && id != "" {
		a.box.session, a.box.quiet, a.box.raise = id, false, true
		a.boxSync()
	}
}

// boxSend is Enter or Send in the box: while it records,
// it finishes the recording and the session sends, the window picture
// with it; a resend's new window picture waits for one more
// confirmation. After a send failed, it sends
// the kept instruction, text and pictures again.
func (a *app) boxSend() {
	if !a.box.open {
		return
	}
	if a.boxPending > 0 {
		// A pasted or dropped picture is still converting: send when it
		// lands, so the accepted picture cannot be left behind.
		a.boxSendQueued = true
		return
	}
	a.boxShare.clearError() // a failed conversion is confirmed by this send
	if a.boxDictationAsk {
		a.boxAskSend = true // once all of it is heard (boxAskHeard)
		a.stopSession()
		return
	}
	if a.boxInterrupt() {
		return
	}
	if a.box.session != "" && a.sess.ID == a.box.session {
		if a.sess.State == session.Recording {
			// The stop is the send (VX-141): the window picture taken
			// next goes without waiting for another Enter.
			a.boxShare.approveReview()
			a.boxShare.approveSend()
			a.stopSession()
			return
		}
		if a.sess.State == session.Recognizing {
			a.boxShare.approveSend() // it goes once it is polished
		}
		if a.sess.State == session.Recognizing && a.sess.ImagePreviewKind == "window" && len(a.sess.ImagePreview) > 0 {
			a.boxShare.approveReview()
		}
		return
	}
	if a.box.sending != "" {
		if a.sess.ID == a.box.sending && a.box.shown && a.sess.ImagePreviewKind == "window" && len(a.sess.ImagePreview) > 0 {
			a.boxShare.approveReview()
			a.boxSync()
		}
		return
	}
	pictures := a.boxPicturesOnly()
	if (a.box.held != "" || pictures) && !a.sess.State.Live() {
		a.box.instruction, a.box.held = a.box.held, ""
		if a.boxAnswered() {
			a.followUp, a.answer.conversation, a.answer.msg = a.answer.id, true, ""
		}
	}
	if a.box.instruction == "" && !pictures && !a.sess.State.Live() && a.boxAnswered() {
		// The card holds an answer: what is typed is the follow-up.
		if typed := strings.TrimSpace(a.boxTextContent()); typed != "" {
			a.followUpTyped(typed)
		}
		return
	}
	if a.box.instruction == "" && !pictures || a.sess.State.Live() {
		return
	}
	a.boxShare.clearReview()
	in := session.TextInput{Raw: a.box.instruction, Selection: a.box.selection}
	req := session.StartRequest{Kind: store.KindRewrite, Box: true, Target: a.box.target, Text: &in}
	if a.followUp != "" && a.followUp == a.answer.id {
		req.Previous, req.Conversation, req.Images = a.answer.turns, a.answer.conv, a.answer.images // still the card's follow-up
	}
	a.box.typedFollowUp = false // a resend keeps its original clear-on-end behavior
	id, n := a.startSessionID(req)
	if n == nil && id != "" {
		a.box.sending, a.box.err, a.box.failed = id, "", false
		a.boxSync()
	}
}

// boxPicturesOnly says whether the box holds pictures and no words to send.
func (a *app) boxPicturesOnly() bool {
	return len(a.box.images) > 0 && a.box.instruction == "" && a.boxNextInstruction() == ""
}

// boxReserve takes a dropped or pasted picture's number: the send
// waits for it (boxPending), and it lands after every earlier number,
// so batches keep the drop order whatever converts first.
func (a *app) boxReserve() int {
	// A new input replaces an earlier failure's hint; a failure within its
	// own batch then stays when a later file of the batch lands.
	a.box.err = ""
	a.boxShare.clearError()
	a.boxPending++
	a.boxShare.start()
	seq := a.boxSeq
	a.boxSeq++
	return seq
}

// boxAttach adds a picture to the box (paste, drop), capped at
// boxMaxImages. The JPEG is encoded once, here, and kept: a send again
// (a retry, another thinking level, a follow-up) has the same bytes in
// the same position, which the server's prefix cache reuses.
func (a *app) boxAttach(jpeg []byte, source ...string) {
	if len(jpeg) == 0 || !a.box.open {
		return
	}
	if a.boxImageCount() >= boxMaxImages {
		a.box.limit = true
		a.boxSync()
		return
	}
	name := i18n.T("Pasted image")
	if len(source) > 0 && source[0] != "" {
		name = source[0]
	}
	bmp, _ := decodeBoxBitmap(jpeg)
	a.boxEditPictures(func(p *boxPictures) {
		p.images = append(p.images, jpeg)
		p.thumbs = append(p.thumbs, bmp)
		p.info = append(p.info, boxImageCaption(bmp, name))
	})
	a.boxSync()
}

// boxRemoveImage takes the picture i out of the box.
func (a *app) boxRemoveImage(i int) {
	if i < 0 || i >= a.boxImageCount() {
		return
	}
	a.boxEditPictures(func(p *boxPictures) {
		if bytes.Equal(p.images[i], a.box.clip.image) {
			a.box.clip.image = nil // pasted again, it is the user's
		}
		p.images = slices.Delete(p.images, i, i+1)
		p.thumbs = slices.Delete(p.thumbs, i, i+1)
		if i < len(p.info) {
			p.info = slices.Delete(p.info, i, i+1)
		}
	})
	a.box.limit = false
	a.boxSync()
}

func (a *app) boxRemoveSelection() {
	a.box.selectionSuppressed = true
	a.boxSync()
}

func (a *app) boxRemoveAutoImage() {
	a.box.automaticImageSuppressed = true
	a.boxSync()
}

func (a *app) boxSessionID() string {
	if a.box.sending != "" {
		return a.box.sending
	}
	return a.box.session
}

// boxSelection is the selection the box shows: the session's while it
// runs, the kept one after a send failed.
func (a *app) boxSelection() string {
	if a.box.selectionSuppressed {
		return ""
	}
	if a.box.session != "" && a.sess.ID == a.box.session {
		return a.sess.Selection
	}
	return a.box.selection
}
