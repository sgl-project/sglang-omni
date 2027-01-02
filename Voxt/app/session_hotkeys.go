package main

// The shortcuts as sessions use them (session_link.go): routing a pressed
// shortcut to an action by the session's phase, and sending the bindings to
// the helper's event tap, or to MyGo's Carbon shortcuts without
// Accessibility.

import (
	"context"
	"encoding/json"
	"errors"
	"slices"
	"strings"
	"time"

	"github.com/egoist/mygo"
	"github.com/sgl-project/sglang-omni/Voxt/internal/core"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
	"github.com/sgl-project/sglang-omni/Voxt/internal/hotkey"
	"github.com/sgl-project/sglang-omni/Voxt/internal/meetdetect"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// ---- shortcuts ----

// hotkeyPhase is the session's phase for routing. An answer streaming
// into its card is Composing: another feature can start while the answer
// finishes in the background; the other busy states wait.
func (a *app) hotkeyPhase() hotkey.Phase {
	if a.bgVisible() && a.bgSess.State.Live() && !a.sess.State.Live() {
		return hotkey.Composing
	}
	switch a.sess.State {
	case session.Recording:
		return hotkey.Recording
	case session.Composing:
		if a.answerBackgroundable() {
			return hotkey.Composing
		}
		return hotkey.Busy
	case session.Reading, session.Recognizing, session.Delivering:
		return hotkey.Busy
	}
	return hotkey.Idle
}

// strictFeature is the feature whose shortcuts stop the session with
// Strict shortcuts on ("": off, any feature's do).
func (a *app) strictFeature() string {
	switch {
	case !a.prefs.Features.StrictShortcuts:
		return ""
	case a.sess.Note:
		return hotkey.Note
	case a.sess.Task:
		if a.sess.ID != "" && a.sess.ID == a.panel.micSession {
			return a.panel.micFeature
		}
		return hotkey.Task
	case a.sess.Kind == store.KindTranslate:
		return hotkey.Translate
	case a.sess.Kind == store.KindRewrite:
		return hotkey.Rewrite
	}
	return hotkey.Transcribe
}

// cardHotkeyGeneration numbers each visible answer-card incarnation. An
// event acts only on the card that was visible when the helper read its id.
func (a *app) cardHotkeyGeneration() uint64 {
	identity := ""
	// A title being typed takes c and r, a session's empty card has
	// nothing for them to act on, and the Rewrite card's input takes them.
	mode := a.overlayModeNow()
	// The pointer over the card: bound whenever it showed, c and r were
	// taken from the app the user types in (wall 146).
	if mode == ovAnswer && (a.cardLetterKeys() || a.cardAwaitsReturn()) && !a.renaming && !a.answer.ui.editing && (a.answer.open || !a.emptyCard) && !a.boxHoldsCard(mode) {
		identity = a.sess.ID + "/draft"
		if a.answer.open {
			identity = a.answer.id + "/open"
		}
	}
	if identity == "" && a.panelLetterKeys() { // tasks_panel_window.go: the task panel's r and c
		identity = "task/" + a.panel.current
	}
	if identity == "" || a.bar.view.Typing { // SGLive's bar has a field too
		a.hotkeyCardIdentity = ""
		return 0
	}
	if identity != a.hotkeyCardIdentity {
		a.hotkeyCardGeneration++
		a.hotkeyCardIdentity = identity
	}
	return a.hotkeyCardGeneration
}

// cardLetterKeys: the pointer on the card binds its letters, but hover alone
// must not take letters typed in a meeting's chat.
func (a *app) cardLetterKeys() bool { return a.ov.cardHover && !a.protectChat() }

// cardAwaitsReturn says a finished result waits to replace a selection.
// Return is the card's then wherever the pointer is, while the app it goes
// into is in front: there it would put a line break over the text still
// selected. In any other app, and in Voxt's own fields, Return stays theirs.
func (a *app) cardAwaitsReturn() bool {
	return a.answer.open && a.answer.replace && !a.answer.readOnly && !a.answer.inserting && a.answer.msg == "" &&
		a.answer.problem == nil && a.answer.text != "" && !a.cardSessionLive() &&
		a.inCardApp(a.front) && !(isSelf(a.front) && a.textFocused())
}

// hotkeyFired acts on a shortcut (the helper's hotkey.event, or a Carbon
// shortcut).
func (a *app) hotkeyFired(e proto.HotkeyEventParams) {
	late := e.Generation > 0 && e.Generation < a.hotkeyGen
	if e.Binding == hotkey.SGLive && (late || a.keyRec.ID != "") {
		if a.bar.process != nil {
			a.bar.process.StopTask() // no longer sure to be for the microphone, but never lost
		}
		return
	}
	if a.keyRec.ID != "" {
		return // sent before the helper heard of the pause
	}
	// An event the helper decided under a configuration since replaced
	// (it was on its way when the session changed) belongs to that old
	// configuration, not to whatever runs now: drop it. Generation 0 is
	// an old helper or a Carbon shortcut the app fired itself.
	if late {
		return
	}
	target := a.front
	if e.Front != nil {
		target = *e.Front
	}
	if e.Binding == hotkey.SGLive {
		if e.Phase == proto.PhaseTrigger {
			a.sgliveKeyPressed() // sglive_run.go: no session of Voxt's
		}
		return
	}
	if e.Binding == proto.HotkeyCancel && !a.sess.State.Live() {
		menu := &a.answer.ui.sessionAddOpen
		if a.taskInFront() {
			menu = &a.tasksUI.sessions.sessionAddOpen
			if a.tasksUI.sessionMoreOpen {
				menu = &a.tasksUI.sessionMoreOpen
			}
		}
		if *menu {
			*menu = false
			a.overlaySync()
			return
		}
	}
	if e.Binding == proto.HotkeyCancel && a.taskInFront() && !a.sess.State.Live() {
		a.panelFold()
		return
	}
	if e.Binding == proto.HotkeyCancel && a.renaming {
		a.endRename() // the cancel shortcut ends the typing first, then closes the card
		return
	}
	if e.Binding == proto.HotkeyCancel && a.answer.ui.editing {
		a.editAnswer(a.answer.ui.draft, false) // the same for the answer's field
		return
	}
	if e.Binding == proto.HotkeyCancel && a.answer.ui.langOpen {
		a.closeLangMenu() // the cancel shortcut closes the menu first, then the card
		return
	}
	if e.Binding == proto.HotkeyCancel && !a.sess.State.Live() && a.bgVisible() && a.bgSess.State.Live() && !a.guestOverRewrite() {
		// The backgrounded answer still streams (the session beside it
		// ended): stop a partial answer, cancel one with no text yet.
		if a.cardSnapshot().CanStop() {
			a.stopLLM()
		} else {
			a.cancelCardSession()
		}
		return
	}
	if e.Binding == proto.HotkeyCancel && a.answer.open {
		switch {
		case !a.sess.State.Live() || a.sess.ID == a.answer.redo:
			// Voxt's: the cancel shortcut closes the card, and stops another language
			// on its way.
			a.closeAnswer()
			return
		case a.followUp != "" && a.followUp == a.answer.id:
			// A follow-up: the cancel shortcut cancels it, the card stays (Voxt's);
			// its answer streaming, it stops there and the card keeps it (#3886).
			if a.sess.CanStop() {
				a.stopLLM()
			} else {
				a.cancelSession()
			}
			return
		}
	}
	if generation, ok := hotkey.ModeAction(e.Binding); ok {
		if generation == a.modeHotkeyGeneration() {
			a.switchNext() // Tab while a session records: the next feature (session_switch.go)
		}
		return
	}
	if action, generation, ok := hotkey.CardAction(e.Binding); ok {
		if generation == 0 || generation != a.cardHotkeyGeneration() {
			return
		}
		if a.panelLetterKeys() && !(a.overlayModeNow() == ovAnswer && (a.cardLetterKeys() || a.cardAwaitsReturn())) {
			a.panelLetter(action)
			return
		}
		switch action {
		case hotkey.CardCopy: // the card's c: what its Copy does (#4127)
			if a.answer.open && a.answer.text != "" && !sessionCardRedoWriting(a.sessionCardProjectionInput()) {
				a.copyAnswer()
			}
		case hotkey.CardRewrite:
			a.followUpAnswer("")
		case hotkey.CardMore:
			if a.answer.open && !a.cardSessionLive() {
				a.toggleResultMenu()
			}
		case hotkey.CardInsert: // Return copies a read-only selection.
			if a.answer.open && a.answer.problem == nil && a.answer.text != "" && !a.cardSessionLive() {
				if a.answer.readOnly {
					a.copyAnswer()
					break
				}
				a.insertAnswer()
			}
		}
		return
	}
	if feature, _, ok := hotkey.ParseID(e.Binding); ok && feature == hotkey.Meeting {
		if e.Phase == proto.PhaseTrigger || e.Phase == proto.PhaseDown {
			a.meetingShortcut()
		}
		return
	}
	finish := a.returnFinishes()
	if e.Binding == hotkey.PasteLast && finish {
		chord, err := hotkey.Parse(a.prefs.Features.PasteLast.Keys)
		returnChord, _ := hotkey.Parse("Return")
		finish = err == nil && chord.Equal(returnChord)
	}
	if feature, _, ok := hotkey.ParseID(e.Binding); ok && feature == hotkey.Rewrite && a.box.open {
		if a.boxDictationAsk && a.sess.State == session.Recording && (e.Phase != proto.PhaseUp || e.Binding == a.sess.HoldBinding) {
			a.boxMicOff()
			return
		}
		if e.Phase == proto.PhaseTrigger && a.sess.State == session.Recognizing && a.sess.ID == a.box.session {
			a.box.sayMore = true // boxEnded
			return
		}
	}
	phase := a.hotkeyPhase()
	d := hotkey.Route(e, phase, a.sess.HoldBinding, a.strictFeature(), a.switching(), finish)
	switch d.Action {
	case hotkey.Switch:
		a.switchFeatureTo(d.Feature, true) // session_switch.go
	case hotkey.Start:
		if n, ok := hotkey.SessionSlot(d.Feature); ok {
			// Session 1, 2 or 3 of the list, or the next one, around (#4005).
			a.sessionShortcut(n, d.Feature == hotkey.SessionNext)
			return
		}
		hold := ""
		if d.Hold {
			hold = e.Binding
		}
		if d.Feature == hotkey.Task && !d.Hold && e.Behavior == proto.BehaviorTap && isSelf(target) &&
			a.quickTaskPreview() && a.taskInFront() && a.panelVisible() && a.panel.keyed &&
			a.tasksUI.draftFocused && a.tasksUI.renameTaskID == "" && !a.tasks.sending && !a.sess.State.Live() &&
			a.taskPanelModel(a.now()).Draft.Ready {
			a.sendTask()
			return
		}
		if (d.Feature == hotkey.Task || d.Feature == hotkey.Transcribe) && isSelf(target) && a.focusedTaskSpeech() {
			a.recordTaskCard(d.Feature, hold)
			return
		}
		if d.Feature == hotkey.Rewrite && a.boxAskNext(target, hold) {
			return
		}
		if d.Feature == hotkey.Rewrite && a.box.open && !a.sess.State.Live() && a.boxKeptSpeech() != "" {
			a.boxSayMore(hold)
			return
		}
		if d.Feature == hotkey.Rewrite || d.Feature == hotkey.Translate && !a.leavesCard(store.KindTranslate, false) {
			a.panel.selected = false
		}
		// In another app than the card's, the Rewrite shortcut begins a new
		// conversation (in a new tab of the open box, which keeps its
		// window and the old tab's card and draft); the card's Continue
		// still follows up from any app (#4013). With sessions on alike:
		// a press in the card's app goes on in its session (wall 157), one
		// in another app is a new session that reads that app's selection
		// (wall 163), and with no card on screen it is a new session (wall 144).
		// A card that quotes what was selected meanwhile goes on with it.
		// A translation on screen is not asked about unless some of it is
		// selected: its Ask button does that.
		asks := a.answer.kind == store.KindRewrite || a.boxAnswered() || a.answer.ui.selection != ""
		if d.Feature == hotkey.Rewrite && asks && (a.inCardApp(target) || a.boxAnswered() && a.boxSelection() != "") && a.followUpWith(hold, false, target) {
			return
		}
		kind := store.KindTranscribe
		switch d.Feature {
		case hotkey.Translate:
			kind = store.KindTranslate
		case hotkey.Rewrite:
			kind = store.KindRewrite
		}
		req := session.StartRequest{Kind: kind, Target: target, HoldBinding: hold}
		if d.Feature == hotkey.Note { // a note, from any app and page: never a try
			req.Note = true
			a.startSession(req)
			return
		}
		if d.Feature == hotkey.Task { // as a note
			if !a.prefs.Features.TasksOn || a.panelTaskKey() { // tasks_panel.go: first to the task that waits
				return
			}
			a.taskKeyPressed() // tasks_controller.go: whom the words are for
			req.Task = true
			if id, _ := a.startSessionID(req); id != "" {
				a.listenForTaskShortcut()
			}
			return
		}
		// VoxtNew in front, on a page with a Try area for it: a try there.
		switch place := a.tryPlace(kind, target); place {
		case placeNone:
		case placeIgnore:
			a.tryIgnored(kind) // onboarding.go
			return
		default:
			req.Try = true
			id, n := a.startSessionID(req)
			a.tryStarted(place, id, n)
			return
		}
		if kind == store.KindRewrite {
			// The Rewrite card with the input box opens with the
			// microphone; the next press (or the hold's release)
			// finishes the recording. An open box keeps its window: the
			// new session opens in a new tab of it.
			var undo func()
			if !a.unsentRewrite() { // else the card goes on with what waits in it
				undo = a.freshSession() // session_slots.go
			}
			if !a.openBox(target, req) && undo != nil {
				undo() // the card stays where it was
			}
			return
		}
		if !a.leavesCard(kind, false) {
			// A Translate that answers on its card is a new session too,
			// as Rewrite is (wall 144): it never takes the place of the
			// session's own card, nor its title (VX-177). An open Rewrite
			// box uses the same legacy guest path before and after saved
			// sessions load; sessionsLoaded is not a behavior switch.
			if a.box.open && a.prefs.Features.Translate.ShowCard {
				a.startSession(req)
				return
			}
			undo := a.freshSession()
			if id, n := a.startSessionID(req); id == "" && undo != nil {
				undo() // switching back clears the overlay's notice
				if n != nil {
					a.showNotice(*n)
				}
			}
			return
		}
		a.startSession(req)
	case hotkey.Stop:
		if a.box.open && a.box.session != "" && a.box.session == a.sess.ID {
			if e.Binding == hotkey.FinishID || e.Binding == hotkey.PasteLast { // Return
				a.boxSend()
				return
			}
			a.boxShortcutStop(target)
		} else if a.boxDictationAsk && (e.Binding == hotkey.FinishID || e.Binding == hotkey.PasteLast) {
			a.boxSend()
		} else if a.taskVoiceOnCard() && (e.Binding == hotkey.FinishID || e.Binding == hotkey.PasteLast) {
			a.sendTaskWhenHeard()
		} else {
			a.stopSession()
		}
	case hotkey.Cancel:
		if a.writingAnswer() && a.sess.CanStop() {
			a.stopLLM() // the writing card's Stop: the answer so far stays (#3886)
			return
		}
		if a.sess.State == session.Composing && a.sess.CanSkip {
			a.skipLLM() // the preview's Use transcript (#3821)
			return
		}
		a.cancelSession()
	case hotkey.Paste:
		a.pasteLast(target)
	}
}

// The Finish binding and paste-last routing must agree about Return.
// A voice task that leaves the keyboard in chat also leaves Return there.
func (a *app) returnFinishes() bool {
	return a.sess.State == session.Recording && !a.sess.Note && a.prefs.Features.ReturnFinishes &&
		(!a.sess.Task || !a.leaveTaskKeyboardOutside())
}

// hotkeyPlan is what the settings' shortcuts become.
func (a *app) hotkeyPlan() hotkey.Plan {
	shown := slices.DeleteFunc(slices.Clone(liveFeatures), a.prefs.Features.IsHidden)
	if !a.prefs.Features.IsHidden(settings.HideMeetings) {
		shown = append(shown, hotkey.Meeting)
	}
	if a.returnFinishes() {
		shown = append(shown, hotkey.FinishID)
	}
	return hotkey.Build(a.prefs.Features, shown)
}

// syncHotkeys sends the shortcuts to the helper (and flips "active" while
// a session runs or the answer card shows), and keeps the Carbon
// fallback in step with the event tap.
func (a *app) syncHotkeys() {
	plan := a.hotkeyPlan()
	cardGeneration := a.cardHotkeyGeneration()
	modeGeneration := a.modeHotkeyGeneration()
	a.syncCarbon(plan)
	if !a.helperReady() {
		a.hotkeysSent = ""
		return
	}
	params := plan.Configure(a.sess.State.Live() || a.answer.open || a.bgID != "")
	if cardGeneration != 0 {
		// The card's single-letter keys (#4127) bind only while it shows.
		bindings := hotkey.CardBindings(cardGeneration, plan.Cancel)
		if a.overlayModeNow() == ovAnswer && (a.cardLetterKeys() || a.cardAwaitsReturn()) {
			actions := []string{hotkey.CardInsert}
			if a.cardLetterKeys() {
				actions = append(actions, hotkey.CardCopy)
				if a.canFollowUp() {
					actions = append(actions, hotkey.CardRewrite)
				}
				if a.answer.open && a.answer.problem == nil && !a.cardSessionLive() {
					actions = append(actions, hotkey.CardMore)
				}
			}
			bindings = hotkey.ResultBindings(cardGeneration, plan.Cancel, actions...)
		}
		params.Bindings = append(slices.Clone(params.Bindings), bindings...)
	}
	if modeGeneration != 0 {
		// Tab switches a recording's feature; bound only then (session_switch.go).
		params.Bindings = append(slices.Clone(params.Bindings), hotkey.ModeBindings(modeGeneration, plan.Cancel)...)
	}
	// The JSON, not %+v: that prints the address of Cancel (a new one from
	// each plan), so every call looked changed, counted the generation up
	// and dropped the events the helper had decided under the last one.
	raw, _ := json.Marshal(params) // plain data: cannot fail
	key := string(raw)
	if key == a.hotkeysSent {
		return
	}
	a.hotkeysSent = key
	a.hotkeyConfigureSequence++
	params.Sequence = a.hotkeyConfigureSequence
	a.hotkeyGen++
	generation := a.hotkeyGen
	params.Generation = generation
	helperCall(a, proto.MethodHotkeyConfigure, params, 5*time.Second, func(st proto.HotkeyStatus, err error) {
		if params.Sequence < a.hotkeyStatusSequence {
			return
		}
		a.hotkeyStatusSequence = params.Sequence
		if err != nil {
			if a.hotkeysSent == key {
				a.hotkeysSent = ""
			}
			if errors.Is(err, context.DeadlineExceeded) && a.hotkeyGen == generation {
				a.syncHotkeys()
			}
			a.logs.Append(core.LogEntry{Time: time.Now(), Level: core.SeverityWarning, Source: sessionSource, Message: "hotkey.configure: " + err.Error()})
			return
		}
		was := a.hotkeys.Installed
		a.hotkeys = st
		if st.Installed != was {
			a.syncCarbon(a.hotkeyPlan())
		}
	})
}

// syncCarbon registers the plan's key shortcuts with MyGo while the
// helper's event tap is not installed (no Accessibility), and removes
// them once it is. Only the real app (it needs mygo.App).
func (a *app) syncCarbon(plan hotkey.Plan) {
	if a.keyRec.ID != "" {
		plan = hotkey.Plan{} // the keys go to the button that records them
	}
	if !a.hasMenu {
		return
	}
	var want []hotkey.Carbon
	if !a.hotkeys.Installed {
		want = plan.Carbon
	}
	if slices.Equal(want, a.carbon) {
		return
	}
	for _, c := range a.carbon {
		mygo.GlobalShortcut.Unregister(c.Accelerator)
	}
	a.carbon = nil
	for _, c := range want {
		err := mygo.GlobalShortcut.Register(c.Accelerator, func() {
			a.post(func() {
				front := a.front
				a.hotkeyFired(proto.HotkeyEventParams{Binding: c.ID, Phase: proto.PhaseTrigger, Behavior: proto.BehaviorTap, Front: &front})
			})
		})
		if err != nil {
			a.logs.Append(core.LogEntry{Time: time.Now(), Level: core.SeverityWarning, Source: sessionSource, Message: "shortcut " + c.Accelerator + ": " + err.Error()})
			continue
		}
		a.carbon = append(a.carbon, c)
	}
}

// inCardApp says whether app is the answer card's (or Voxt, or unknown).
func (a *app) inCardApp(app proto.App) bool {
	return app.BundleID == "" || isSelf(app) || strings.EqualFold(app.BundleID, a.answer.target.BundleID)
}

func meetingApp(bundle string) bool { return bundle == "zoom.us" || meetdetect.IsNative(bundle) }

func (a *app) protectChat() bool { return a.meetingActive() || meetingApp(a.front.BundleID) }
