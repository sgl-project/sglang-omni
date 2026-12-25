package main

// Starting and stopping sessions (session_link.go): what blocks one (the
// helper, the services a feature needs), starting it (or a try), stopping,
// cancelling, the menu bar's toggle, and pasting the last result again.

import (
	"context"
	"os"
	"strings"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/deliver"
	"github.com/sgl-project/sglang-omni/Voxt/internal/dictation"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/local"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
	"github.com/sgl-project/sglang-omni/Voxt/internal/uitext"
)

// helperReady reports whether the helper can record.
func (a *app) helperReady() bool {
	return a.hstatus.State == helper.Ready
}

// sessionBlocker checks, without I/O, what a session of kind needs: a
// running helper, a speech model (Transcribe, Rewrite: Translate may
// translate a selection without one) and a language model (Translate,
// Rewrite). It returns the notice that says what is missing, or nil.
func (a *app) sessionBlocker(kind store.Kind) *sessionNotice {
	if !a.helperReady() {
		return &sessionNotice{text: i18n.T("The helper is not running."), action: actionHelper}
	}
	if kind != store.KindTranslate {
		if n := a.speechWaits(kind); n != nil {
			return n
		}
		if _, ok := a.featureModel(local.ASR, string(kind)); !ok {
			return &sessionNotice{text: i18n.T("No speech model is installed."), action: actionModels}
		}
	}
	if kind != store.KindTranscribe {
		if _, ok := a.featureModel(local.LLM, string(kind)); !ok {
			return &sessionNotice{text: i18n.T("No language model is set up."), action: actionLanguage}
		}
	}
	return nil
}

// speechWaits is the notice that a session of kind waits for the
// recommended speech model, still downloading, nil when it does not: it
// would otherwise fall back on System dictation (another permission,
// perhaps a language it lacks) or on nothing. A model of the feature's
// own, a remote service or System dictation chosen by the user go on.
func (a *app) speechWaits(kind store.Kind) *sessionNotice {
	if featureOf(a.prefs, string(kind)).ASR == dictation.ModelID {
		return nil
	}
	if m, ok := a.featureModel(local.ASR, string(kind)); ok && m.ID != dictation.ModelID {
		return nil
	}
	st := a.modelStatus[a.obSpeech()]
	if !st.Downloading {
		return nil
	}
	return &sessionNotice{text: i18n.T("The speech model is still downloading (%d%%).", downloadPercent(st)), action: actionModels}
}

// startTranscribe starts a Transcribe session (startSession).
func (a *app) startTranscribe(target proto.App, hold string, try bool) *sessionNotice {
	return a.startSession(session.StartRequest{Kind: store.KindTranscribe, Target: target, HoldBinding: hold, Try: try})
}

// startSession starts a session for the app req.Target (the app in front
// when the shortcut fired); req.HoldBinding names the long-pressed
// binding; a try keeps the result on its page. When something it needs
// is missing it returns the notice saying so, which a shortcut's session
// shows in the overlay (a try shows it on the page); nil when it started
// (or a session runs already).
func (a *app) startSession(req session.StartRequest) *sessionNotice {
	_, n := a.startSessionID(req)
	return n
}

// startSessionID is startSession that also returns the session's id ("" when
// none started), so a Try area can tell its own session from any other.
func (a *app) startSessionID(req session.StartRequest) (string, *sessionNotice) {
	if a.mgr == nil {
		return "", nil
	}
	if a.bgID != "" && a.bgSess.State.Live() && !a.leavesCard(req.Kind, req.Try) {
		return "", nil // only a run without a card may run beside the background answer
	}
	if n := a.sessionBlocker(req.Kind); n != nil {
		if !req.Try {
			a.showNotice(*n)
		}
		return "", n
	}
	if n := a.speechWaits(req.Kind); n != nil { // Translate: only when it comes to speech
		req.SpeechWait = n.text
	}
	if a.sess.State.Live() {
		// A run without a card starts beside a streaming Rewrite or
		// Translate answer: the answer finishes in the background (wall 116).
		// Anything else waits, as before, a try too: it would clear the
		// card. The answer backgrounds only once the session can start,
		// or a refused start would leave a.sess frozen on the answer's
		// last live snapshot.
		if !a.leavesCard(req.Kind, req.Try) || !a.backgroundAnswer() {
			return "", nil
		}
	}
	if a.box.open && !req.Box && !a.leavesCard(req.Kind, req.Try) {
		// A session that is not the box's replaces it; a run without a
		// card leaves it alone, answered or not (wall 116, wall 158):
		// it types into the app in front, the card's own field included.
		a.closeBox()
	}
	// A new session closes the card it does not follow up, and the one
	// waiting under it: one card at a time (#5577; it used to stay
	// for a run without a card, wall 116, and come back after one, #4013).
	// A run without a card keeps the Rewrite box while it waits for its
	// instruction (nothing answered: walls 158, 177) or while it is
	// dictated into (VoxtNew in front); a streaming answer in the
	// background keeps its card; a try without a card leaves it, as before.
	switch {
	case len(req.Previous) != 0:
	case req.Try:
		if !a.leavesCard(req.Kind, req.Try) {
			a.setAside(true)
		}
	case a.box.open && a.leavesCard(req.Kind, false) && (req.Target.PID == os.Getpid() || !a.boxAnswered()), a.bgVisible() && a.bgSess.State.Live():
	default:
		if a.box.open && !req.Box {
			a.closeBox()
		}
		a.under = answerCard{}
		a.setAside(true) // a try's: nothing waits under the new session
	}
	a.notice = nil
	id, err := a.mgr.Start(req)
	if err != nil {
		a.resurface()  // no session took the card's place
		return "", nil // a session runs already
	}
	return id, nil
}

// startTry starts a try of kind (a Try area's Start).
func (a *app) startTry(kind store.Kind) (string, *sessionNotice) {
	return a.startSessionID(session.StartRequest{Kind: kind, Try: true})
}

// stopSession stops the recording (the shortcut, the menu bar).
func (a *app) stopSession() {
	a.closeLangMenu()
	if a.mgr != nil && a.sess.State == session.Recording {
		a.mgr.Stop(a.sess.ID)
	}
}

// cancelSession cancels the session (the cancel shortcut, the answer card's Close).
func (a *app) cancelSession() {
	if a.mgr != nil && a.sess.State.Live() {
		a.mgr.Cancel(a.sess.ID)
	}
}

// skipLLM inserts the recognised text of the live session in place of
// the language model's answer (session.Manager's SkipLLM).
func (a *app) skipLLM() {
	if a.mgr != nil {
		a.mgr.SkipLLM(a.sess.ID)
	}
}

// stopLLM ends the answer streaming into the card where it is; the card
// keeps it (session.Manager's StopLLM).
func (a *app) stopLLM() {
	a.closeLangMenu()
	if a.mgr != nil {
		a.mgr.StopLLM(a.cardSnapshot().ID)
	}
}

// toggleTranscribe is the menu bar's Start / Stop transcribing.
func (a *app) toggleTranscribe() {
	switch {
	case a.sess.State == session.Recording:
		a.stopSession()
	case !a.sess.State.Live() || a.answerBackgroundable():
		a.startTranscribe(a.front, "", false)
	}
}

// setDelivery records in the history how a result left the card, and
// the app it was inserted into when that is not the entry's (into: zero
// otherwise).
func (a *app) setDelivery(id, how string, into proto.App) {
	h := a.lib.store.History()
	a.async(func() {
		ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		e, err := h.Get(ctx, id)
		if err != nil {
			return // not kept
		}
		e.Delivery = how
		e.InsertedBundle, e.InsertedName = into.BundleID, into.Name
		if err := h.Put(ctx, e); err == nil {
			a.post(a.historyChanged)
		}
	})
}

// pasteLast pastes the last result into target (⌃⌘V, the menu bar).
func (a *app) pasteLast(target proto.App) {
	if a.mgr == nil {
		return
	}
	text := a.mgr.Last()
	if text == "" {
		a.showNotice(sessionNotice{text: i18n.T("Nothing to paste yet.")})
		return
	}
	io := a.textIO() // family_runtime.go: the family's paste rule
	a.async(func() {
		ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		res := deliver.Insert(ctx, io, deliver.Request{Text: text, Target: target, VerifyMS: deliver.DefaultVerifyMS})
		a.post(func() {
			if !res.Inserted {
				a.showNotice(sessionNotice{text: uitext.DeliveryText(res, target)})
			}
		})
	})
}

// loadLast reads the newest delivered result from the history, for
// "paste the last result" after a restart.
func (a *app) loadLast() {
	if a.lastLoaded || a.mgr == nil {
		return
	}
	a.lastLoaded = true
	h, mgr := a.lib.store.History(), a.mgr
	a.async(func() {
		ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		es, err := h.List(ctx, store.HistoryQuery{Limit: 20})
		if err != nil {
			return
		}
		for _, e := range es {
			if e.Status == store.StatusDone && strings.TrimSpace(e.Result) != "" {
				mgr.SetLast(e.Result)
				return
			}
		}
	})
}

// leavesCard says whether a run of kind types into the app in front
// without a card of its own, so it leaves the answer and Rewrite cards
// where they are: Transcribe (wall 116, wall 158) and Translate with its
// card off (wall 177). A try on a settings page clears the card.
func (a *app) leavesCard(kind store.Kind, try bool) bool {
	return !try && (kind == store.KindTranscribe || kind == store.KindTranslate && !a.prefs.Features.Translate.ShowCard)
}
