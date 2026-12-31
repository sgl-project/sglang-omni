package main

// Notices: the overlay's one-line messages after a session (a problem and
// a way forward, or a green check), how long each shows, and what their
// buttons do.

import (
	"cmp"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/local"
	"github.com/sgl-project/sglang-omni/Voxt/internal/providers"
)

// Notice actions: where the notice's button goes.
const (
	actionNone        = ""
	actionModels      = "models"
	actionLanguage    = "language" // the Language models page (remote_page.go)
	actionPermissions = "permissions"
	actionHelper      = "helper"
	actionRetry       = "retry"        // the session's entry, in History (history_retry.go)
	actionPolishRetry = "polish-retry" // the answer card's polish-only retry
	actionSignIn      = "signin"       // the ChatGPT (Codex) dialog (remote_chatgpt.go)
	actionMeeting     = "meeting"      // the meeting entry names, in Meetings
	actionUndo        = "undo"         // the notice's undo
	actionSound       = "sound"        // System Settings' sound input
	actionUsage       = "usage"        // the ChatGPT usage page, in the browser
	actionSGLive      = "sglive"       // SGLive's settings
	actionSGLiveAgain = "sglive-again" // its bar, with the microphone off
)

// sessionNotice is a one-line message in the overlay, where
// the pill's waveform goes: an error and a way forward (a click), hidden
// after a few seconds.
type sessionNotice struct {
	text, more string
	localize   func(*i18n.Translator) string // when set, supplies text in the language of the overlay
	action     string
	entry      string        // actionRetry's history entry, actionMeeting's meeting
	warn       bool          // a warning (the session went on), not an error
	ok         bool          // done as asked (a term added, a note saved), not a problem
	info       bool          // neither done nor wrong (a draft kept)
	quiet      bool          // nothing was heard: grey words, a flat line for the waveform
	mic        bool          // what is wrong with the microphone
	seq        int           // which notice: its timer hides only itself
	over       bool          // shows before the card that came back as its session ended (#4013)
	hold       time.Duration // how long it shows; 0 is okTime or noticeTime
	// then runs when its time is up (not when a click or the next
	// session hides it): the notice that follows it.
	then func()
	undo func() // actionUndo's
}

// noticeTime is how long a notice shows. Shorter ones have nothing more
// to read: okTime a green check (added, saved), noSpeechTime Didn’t
// hear anything. micTime: long enough to reach for Sound settings….
const (
	noticeTime   = 5 * time.Second
	okTime       = 2 * time.Second
	noSpeechTime = 1500 * time.Millisecond
	micTime      = 6 * time.Second

	soundInputURL = "x-apple.systempreferences:com.apple.preference.sound?input"
)

// showNotice shows a notice in the overlay; it hides by itself.
func (a *app) showNotice(n sessionNotice) {
	a.noticeSeq++
	seq := a.noticeSeq
	n.seq = seq
	a.notice = &n
	a.overlaySync()
	hold := n.hold
	switch {
	case hold > 0:
	case n.ok:
		hold = okTime
	default:
		hold = noticeTime
	}
	a.later(hold, func() {
		if a.notice != nil && a.notice.seq == seq {
			if then := a.notice.then; then != nil {
				then() // in its place, without hiding the overlay between
			} else {
				a.closeNotice()
			}
		}
	})
}

// noticeMoved says where an inserted result went when that is another app
// than target, the one the session started in. One that went where it was
// asked for says nothing: the text is there to see. over: before a card
// that came back.
func (a *app) noticeMoved(into, target proto.App, over bool) {
	if a.notice != nil || a.sess.State.Live() || into.PID == 0 || target.PID == 0 || into.PID == target.PID {
		return
	}
	a.showNotice(sessionNotice{text: i18n.T("Inserted into %s", cmp.Or(into.Name, i18n.T("another app"))), ok: true, over: over})
}

// closeNotice hides the notice.
func (a *app) closeNotice() {
	a.notice = nil
	a.overlaySync()
}

// noticeAction runs a notice's button.
func (a *app) noticeAction(action string) {
	entry, undo := "", func() {}
	if a.notice != nil {
		entry, undo = a.notice.entry, a.notice.undo
	}
	a.closeNotice()
	switch action {
	case actionRetry:
		a.retryFromNotice(entry)
	case actionPolishRetry:
		a.retryPolish()
	case actionModels:
		a.showMainWindow()
		a.navigate(modelsPath)
	case actionLanguage:
		a.showMainWindow()
		a.navigate(remotePath)
	case actionPermissions:
		a.showMainWindow()
		a.navigate("/settings/permissions")
	case actionHelper:
		a.restartHelper()
	case actionSignIn:
		a.showMainWindow()
		a.completeSetup(local.LLM, providers.ChatGPT)
	case actionMeeting:
		a.showMainWindow()
		a.openMeetingDetail(entry)
	case actionUndo:
		undo()
	case actionSound:
		openExternal(systemSettingsURL(soundInputURL))
	case actionSGLive:
		a.showMainWindow()
		a.navigate(sgliveSetupPath)
	case actionSGLiveAgain:
		a.openSGLive(false)
	case actionUsage:
		go openBrowser(chatgptUsageURL)
	}
}
