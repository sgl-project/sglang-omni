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
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// ---- shortcuts ----

// hotkeyPhase is the session's phase for routing. An answer streaming
// into its card is Composing: the transcribe shortcut can start beside
// it (wall 116); the other busy states wait.
func (a *app) hotkeyPhase() hotkey.Phase {
	if a.bgID != "" && a.bgSess.State.Live() && !a.sess.State.Live() {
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
	// Hover alone must not intercept letters typed in the meeting chat.
	if a.protectChat() {
		a.hotkeyCardIdentity = ""
		return 0
	}
	identity := ""
	// A title being typed takes c and r, a session's empty card has
	// nothing for them to act on, and the Rewrite card's input takes them.
	mode := a.overlayModeNow()
	// The pointer over the card: bound whenever it showed, c and r were
	// taken from the app the user types in (wall 146).
	if mode == ovAnswer && a.ov.cardHover && !a.renaming && (a.answer.open || !a.emptyCard) && !a.boxHoldsCard(mode) {
		identity = a.sess.ID + "/draft"
		if a.answer.open {
			identity = a.answer.id + "/open"
		}
	}
	if identity == "" && a.panelLetterKeys() { // tasks_panel_window.go: the task panel's r and c
		identity = "task/" + a.panel.current
	}
	if identity == "" {
		a.hotkeyCardIdentity = ""
		return 0
	}
	if identity != a.hotkeyCardIdentity {
		a.hotkeyCardGeneration++
		a.hotkeyCardIdentity = identity
	}
	return a.hotkeyCardGeneration
}

// hotkeyFired acts on a shortcut (the helper's hotkey.event, or a Carbon
// shortcut).
func (a *app) hotkeyFired(e proto.HotkeyEventParams) {
	// An event the helper decided under a configuration since replaced
	// (it was on its way when the session changed) belongs to that old
	// configuration, not to whatever runs now: drop it. Generation 0 is
	// an old helper or a Carbon shortcut the app fired itself.
	if e.Generation > 0 && e.Generation < a.hotkeyGen {
		return
	}
	target := a.front
	if e.Front != nil {
		target = *e.Front
	}
	if a.pressDuringSelection(e) { // dictionary_selection.go
		return
	}
	if e.Binding == proto.HotkeyCancel && a.taskInFront() && !a.sess.State.Live() {
		a.panelFold()
		return
	}
	if e.Binding == proto.HotkeyCancel && a.renaming {
		a.endRename() // the cancel shortcut ends the typing first, then closes the card
		return
	}
	if e.Binding == proto.HotkeyCancel && a.answer.ui.langOpen {
		a.closeLangMenu() // the cancel shortcut closes the menu first, then the card
		return
	}
	if e.Binding == proto.HotkeyCancel && !a.sess.State.Live() && a.bgVisible() && a.bgSess.State.Live() {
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
	if action, generation, ok := hotkey.CardAction(e.Binding); ok {
		if generation == 0 || generation != a.cardHotkeyGeneration() {
			return
		}
		if a.panelLetterKeys() && !(a.overlayModeNow() == ovAnswer && a.ov.cardHover) {
			a.panelLetter(action)
			return
		}
		switch action {
		case hotkey.CardCopy: // the card's c: what its Copy does (#4127)
			if a.answer.open && a.answer.text != "" && !sessionCardRedoWriting(a.sessionCardProjectionInput()) {
				a.copyAnswer()
			}
		case hotkey.CardInsert: // the card's r: what its Insert does
			if a.answer.open && a.answer.problem == nil && a.answer.text != "" && !a.cardSessionLive() {
				a.insertAnswer()
			}
		}
		return
	}
	finish := a.returnFinishes()
	if e.Binding == hotkey.PasteLast && finish {
		chord, err := hotkey.Parse(a.prefs.Features.PasteLast.Keys)
		returnChord, _ := hotkey.Parse("Return")
		finish = err == nil && chord.Equal(returnChord)
	}
	phase := a.hotkeyPhase()
	d := hotkey.Route(e, phase, a.sess.HoldBinding, a.strictFeature(), finish)
	switch d.Action {
	case hotkey.Start:
		if n, ok := hotkey.SessionSlot(d.Feature); ok {
			// Session 1, 2 or 3 of the list, or the next one, around (#4005).
			a.sessionShortcut(n, d.Feature == hotkey.SessionNext)
			return
		}
		if phase == hotkey.Composing && d.Feature != hotkey.Transcribe && (d.Feature != hotkey.Translate || !a.leavesCard(store.KindTranslate, false)) {
			return // only a run without a card starts beside a streaming answer (wall 116, wall 177)
		}
		hold := ""
		if d.Hold {
			hold = e.Binding
		}
		// In the Rewrite card holding an answer, the dictation shortcuts
		// speak the next instruction too, as the Rewrite shortcut does:
		// they used to dictate into its input, which then waited for Enter.
		if d.Feature == hotkey.Rewrite || d.Feature == hotkey.Translate && !a.leavesCard(store.KindTranslate, false) {
			a.panel.selected = false
		}
		if !a.taskInFront() && (d.Feature == hotkey.Transcribe || d.Feature == hotkey.Note) && isSelf(target) && a.boxAnswered() && a.followUpWith(hold, "", target) {
			return
		}
		// In another app than the card's, the Rewrite shortcut begins a new
		// conversation (the card waits under it, setAside); the card's
		// Continue still follows up from any app (#4013). With sessions on
		// alike: a press in the card's app goes on in its session (wall
		// 157), one in another app is a new session that reads that app's
		// selection (wall 163), and with no card on screen it is a new
		// session (wall 144).
		if d.Feature == hotkey.Rewrite && a.inCardApp(target) && a.followUpWith(hold, "", target) {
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
				a.panelListen()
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
			a.tryStarted(place, kind, id, n)
			return
		}
		if kind == store.KindTranscribe {
			a.transcribeOrAddSelection(req) // dictionary_selection.go: a few words selected go to the dictionary
			return
		}
		if kind == store.KindRewrite {
			// The Rewrite card with the input box opens with the
			// microphone; the next press (or the hold's release)
			// finishes the recording and sends.
			undo := a.freshSession() // session_slots.go
			if !a.openBox(target, req) && undo != nil {
				undo() // the card stays where it was
			}
			return
		}
		if !a.leavesCard(kind, false) {
			// A Translate that answers on its card is a new session too,
			// as Rewrite is (wall 144): it never takes the place of the
			// session's own card, nor its title (VX-177).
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
			a.boxShortcutSend()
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

// Return ends recording, including task dictation, with Settings → Shortcuts'
// switch on. The plan binds Finish then, and routing reads it for a
// paste-last tap on the same key.
func (a *app) returnFinishes() bool {
	if a.sess.Task && a.leaveTaskKeyboardOutside() {
		return false
	}
	return a.sess.State == session.Recording && !a.sess.Note && a.prefs.Features.ReturnFinishes
}

// hotkeyPlan is what the settings' shortcuts become.
func (a *app) hotkeyPlan() hotkey.Plan {
	shown := slices.DeleteFunc(slices.Clone(liveFeatures), a.prefs.Features.IsHidden)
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
	paused := a.keysListening
	if paused {
		plan = hotkey.Plan{} // the keys go to the field that records them
	}
	cardGeneration := a.cardHotkeyGeneration()
	a.syncCarbon(plan)
	if !a.helperReady() {
		a.hotkeysSent = ""
		return
	}
	params := plan.Configure(a.sess.State.Live() || a.answer.open || a.bgID != "")
	if cardGeneration != 0 && !paused {
		// The card's single-letter keys (#4127) bind only while it shows.
		params.Bindings = append(slices.Clone(params.Bindings), hotkey.CardBindings(cardGeneration, plan.Cancel)...)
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
		if paused {
			// With no bindings the helper removes its tap: off on purpose
			// while a shortcut field records keys, not for want of
			// Accessibility. Read as missing, it put up the "Without
			// Accessibility" notice beside the field (whose Open Permissions
			// went with the notice once the field lost the focus) and
			// registered the Carbon fallback, which took the keys.
			st.Installed = was
		}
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
	if !a.hasMenu {
		return
	}
	var want []string
	byAcc := map[string]string{}
	if !a.hotkeys.Installed {
		for _, c := range plan.Carbon {
			want = append(want, c.Accelerator)
			byAcc[c.Accelerator] = c.ID
		}
	}
	if strings.Join(want, "\n") == strings.Join(a.carbon, "\n") {
		return
	}
	for _, acc := range a.carbon {
		mygo.GlobalShortcut.Unregister(acc)
	}
	a.carbon = nil
	for _, acc := range want {
		id := byAcc[acc]
		err := mygo.GlobalShortcut.Register(acc, func() {
			a.post(func() {
				front := a.front
				a.hotkeyFired(proto.HotkeyEventParams{Binding: id, Phase: proto.PhaseTrigger, Behavior: proto.BehaviorTap, Front: &front})
			})
		})
		if err != nil {
			a.logs.Append(core.LogEntry{Time: time.Now(), Level: core.SeverityWarning, Source: sessionSource, Message: "shortcut " + acc + ": " + err.Error()})
			continue
		}
		a.carbon = append(a.carbon, acc)
	}
}

// inCardApp says whether app is the answer card's (or Voxt, or unknown).
func (a *app) inCardApp(app proto.App) bool {
	return app.BundleID == "" || isSelf(app) || strings.EqualFold(app.BundleID, a.answer.target.BundleID)
}

// Zoom chat can have the keyboard even when Voxt is not recording a meeting.
func zoomApp(bundle string) bool { return bundle == "us.zoom.xos" || bundle == "zoom.us" }

func (a *app) protectChat() bool { return a.meetingActive() || zoomApp(a.front.BundleID) }
