package main

// Starting and stopping sessions (session_link.go): what blocks one (the
// helper, the services a feature needs), starting it (or a try), stopping,
// cancelling, the menu bar's toggle, and pasting the last result again.

import (
	"context"
	"encoding/json"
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
	if n := a.sessionBlocker(req.Kind); n != nil {
		if !req.Try {
			a.showNotice(*n)
		}
		return "", n
	}
	if n := a.speechWaits(req.Kind); n != nil { // Translate: only when it comes to speech
		req.SpeechWait = n.text
	}
	focused := a.askFocused(req.Target)
	inAsk := focused && req.Kind == store.KindTranscribe && !req.Try && !req.Note && !req.Task
	if req.Try && (a.sess.State.Live() || a.bgID != "") {
		return "", nil
	}
	if a.sess.State.Live() {
		if !a.answerBackgroundable() {
			return "", nil
		}
		if !a.backgroundAnswer() {
			return "", nil
		}
	}
	if !req.Try && len(req.Previous) == 0 && req.Replaces == "" {
		if !inAsk { // Ask's own answer goes on beside a dictation into it
			wasStreaming := a.bgID != "" && a.bgSlot == a.slot
			if wasStreaming {
				if a.box.open {
					a.rememberAskDraft()
				}
				a.detachAnswer()
			}
			if a.box.open && (!req.Box || wasStreaming) {
				if focused && isSelf(req.Target) && a.box.target.PID != 0 {
					req.Target = a.box.target // the app the user was in before Ask
					defer a.giveFrontBack(req.Target.PID)()
				}
				a.boxGivesPlace()
				if wasStreaming {
					a.dropBox()
				} else {
					a.closeBox()
				}
			}
			a.under, a.answer = answerCard{}, answerCard{}
			a.followUp, a.emptyCard = "", false
		}
	} else if req.Try && !a.leavesCard(req.Kind, req.Try) {
		a.setAside(true)
	}
	a.notice = nil
	req.Composer = inAsk
	if req.Task {
		// A delayed synthetic Copy can land in chat as the user changes windows.
		req.SelectionWithoutCopy = a.protectChat() || meetingApp(req.Target.BundleID)
	}
	id, err := a.mgr.Start(req)
	if err != nil {
		a.resurface()  // no session took the card's place
		return "", nil // a session runs already
	}
	if inAsk {
		a.boxDictationID = id
	}
	return id, nil
}

// askFocused reports whether the user types in the Ask card, target being
// the app in front. Over another app's full screen the card takes the
// keyboard without bringing Voxt in front (boxPanel).
func (a *app) askFocused(target proto.App) bool {
	if !a.box.open || !a.box.shown || !a.box.ui.editorActive {
		return false
	}
	if a.box.win != nil {
		return a.box.win.IsFocused()
	}
	return isSelf(target)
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

const lastResultKey = "last-result"

// rememberLastResult persists the result paste-last can still insert. The
// document is separate from history: turning history off must not take the
// last insert away.
func (a *app) rememberLastResult(s session.Snapshot) {
	if a.mgr == nil || s.State != session.Done || s.Result == "" || s.Try || s.Note || s.Task {
		return
	}
	a.saveLastResult(a.mgr.Last())
}

// saveLastResult writes the newest insertable result, never an older write
// over a newer one. The in-memory result remains usable if the write fails.
func (a *app) saveLastResult(text string) {
	if text == "" || a.lib == nil || a.lib.store == nil {
		return
	}
	data, err := json.Marshal(text)
	if err != nil {
		return
	}
	seq := a.lastResultSeq.Add(1)
	documents := a.lib.store.Documents()
	a.async(func() {
		a.lastResultWrite.Lock()
		defer a.lastResultWrite.Unlock()
		if seq != a.lastResultSeq.Load() {
			return
		}
		ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		_ = documents.Put(ctx, lastResultKey, data) // a failed write must not clear the live result
	})
}

// loadLast restores the last result for "paste the last result" after a
// restart. History stays authoritative when enabled; the separate document
// restores the result with history off or when no history entry remains.
func (a *app) loadLast() {
	if a.lastLoaded || a.mgr == nil {
		return
	}
	a.lastLoaded = true
	keepHistory := a.prefs.Privacy.KeepHistory
	documents, history, mgr := a.lib.store.Documents(), a.lib.store.History(), a.mgr
	a.async(func() {
		ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		var text string
		fromHistory := false
		if keepHistory {
			es, err := history.List(ctx, store.HistoryQuery{Limit: 20})
			if err != nil {
				return
			}
			for _, e := range es {
				if e.Status == store.StatusDone && strings.TrimSpace(e.Result) != "" {
					text, fromHistory = e.Result, true
					break
				}
			}
		}
		if text == "" {
			if data, ok, err := documents.Get(ctx, lastResultKey); err == nil && ok {
				_ = json.Unmarshal(data, &text) // a malformed document leaves no result to restore
			}
		}
		if text == "" {
			return
		}
		a.post(func() {
			mgr.SetLast(text)
			// Do not write a stale fallback over a result completed while the
			// history was being read.
			if fromHistory && mgr.Last() == text {
				a.saveLastResult(text)
			}
		})
	})
}

// leavesCard says whether a feature ordinarily types into the app in front
// without starting a new conversation slot.
func (a *app) leavesCard(kind store.Kind, try bool) bool {
	return !try && (kind == store.KindTranscribe || kind == store.KindTranslate && !a.prefs.Features.Translate.ShowCard)
}
