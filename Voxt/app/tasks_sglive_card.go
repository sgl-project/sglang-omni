package main

// What the events of an SGLive gateway put on a task's card.

import (
	"errors"
	"slices"
	"strconv"
	"strings"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/harness"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/sglive"
)

// take moves the task on by one event of its requests. It needs link.mu.
func (r *sgliveRun) take(e sglive.Event) {
	if r.turn.Begins(e) {
		// Note (Jiaxin Deng): Try again sends these words, and without the new ones it would do the replaced task.
		screen := r.replied
		screen.run, screen.request = r, e.Request
		screen.did, screen.own = &sgliveDid{}, false
		r.snap.Words = append(slices.Clip(r.snap.Words), screen.said...)
		r.sent[e.Request], r.blocked = &screen, ""
		// A stop can end the request before the gateway says anything else of it.
		if e.Type == "user_text" && r.snap.State != harness.Stopping { // it can begin after the user pressed Stop
			r.link.hand.Begin(e.Request, &screen)
		}
	}
	refused := r.turn.Refuses(e)
	if !r.turn.Apply(e) {
		return
	}
	if e.Type == "task" {
		r.looks = e.Route == "look"
	}
	now := time.Now()
	step := harness.Step{ID: e.Request + "/" + strconv.Itoa(e.ActionID), Tool: screenTool, Detail: e.ActionText(), Done: true, Started: now}
	switch {
	case e.Type == "action":
		step.Failed = e.Status == "failed"
		r.snap.Steps = append(slices.Clip(r.snap.Steps), step)
	case e.Type == "declined":
		step.Denied = true
		r.snap.Steps = append(slices.Clip(r.snap.Steps), step)
	case e.Type == "action_feedback" && e.Status == "no_effect":
		if i := slices.IndexFunc(r.snap.Steps, func(s harness.Step) bool { return s.ID == step.ID }); i >= 0 {
			r.snap.Steps = slices.Clone(r.snap.Steps) // a Snapshot has the old ones
			r.snap.Steps[i].Detail = i18n.T("%s (no change seen)", r.snap.Steps[i].Detail)
		}
	case refused:
		r.snap.Said = append(slices.Clip(r.snap.Said), harness.Said{Text: refusal(e), At: now, Reply: true})
	}
	r.showAsk()
	if !r.turn.Over() {
		r.touch()
		return
	}
	switch end := r.turn.Outcome(); {
	case end == nil || end.Type == "declined":
		r.finish(harness.Stopped)
	case end.Type == "error":
		reason := sgliveReason(*end)
		if r.blocked != "" && reason != reasonSGLiveModel {
			reason = r.blocked
		}
		r.fail(reason, errors.New(end.Message))
	case end.Type == "ignored":
		r.snap.Result = refusal(*end)
		r.finish(harness.Waiting)
	default:
		r.snap.Result = end.Answer
		r.finish(harness.Waiting)
	}
}

// blocks notes what kept Voxt from looking or typing the last time, which the
// card says in words of its own.
func (r *sgliveRun) blocks(reason harness.Reason) {
	if r == nil {
		return // a test without a request
	}
	r.link.mu.Lock()
	r.blocked = reason
	r.link.mu.Unlock()
}

// showAsk puts what the gateway waits for on the card. It needs link.mu.
func (r *sgliveRun) showAsk() {
	open := r.turn.Ask
	if r.snap.State == harness.Stopping {
		return
	}
	if r.press.open() {
		r.snap.State, r.snap.Asks = harness.Asking, []harness.Ask{r.press.ask}
		return
	}
	if open.ID == 0 {
		r.snap.State, r.snap.Asks = harness.Working, nil
		return
	}
	// The gateway counts confirmations and questions apart, and again after a restart.
	kind := "confirm"
	if open.Question {
		kind = "question"
	}
	id := open.Request + "/" + kind + "/" + strconv.Itoa(open.ID)
	if len(r.snap.Asks) > 0 && r.snap.Asks[0].ID == id {
		return
	}
	ask := harness.Ask{ID: id, Step: harness.Step{ID: id, Tool: screenTool, Detail: open.Text, Started: time.Now()}}
	if open.Question {
		ask.Questions = []harness.Question{{ID: id, Text: open.Text}}
	}
	r.snap.State, r.snap.Asks = harness.Asking, []harness.Ask{ask}
}

// sgliveAsk is what the user allows, in app. about.What keeps its risky words
// already (sglive.askText).
func sgliveAsk(about sglive.Question, app string) string {
	const most = 40
	app = strings.Join(strings.Fields(app), " ")
	if letters := []rune(app); len(letters) > most {
		app = string(letters[:most]) + "…"
	}
	what, unnamed := about.What, about.Unnamed
	if unnamed && what == "" {
		what, unnamed = i18n.T("a button without a name"), false
	}
	ask := i18n.T("click %s", what)
	if app != "" {
		ask = i18n.T("click %s in %s", what, app)
	}
	switch {
	case unnamed:
		ask = i18n.T("%s (SGLive's words for a button without a name, on a checkout page)", ask)
	case about.Checkout:
		ask = i18n.T("%s (on a checkout page)", ask)
	}
	return ask
}

func sgliveDialReason(err error) harness.Reason {
	switch {
	case errors.Is(err, sglive.ErrTooOld):
		return reasonSGLiveOld
	case errors.Is(err, sglive.ErrInUse):
		return reasonSGLiveInUse
	}
	return reasonSGLiveAway
}

func sgliveReason(e sglive.Event) harness.Reason {
	switch e.Code {
	case "model":
		return reasonSGLiveModel
	case "screen":
		return reasonSGLiveScreen
	}
	return reasonSGLiveError
}

// sgliveProblem says in words why a task failed.
func sgliveProblem(translator *i18n.Translator, reason harness.Reason) string {
	switch reason {
	case reasonSGLiveAway:
		return translator.T("Could not reach SGLive. Check that its gateway is running.")
	case reasonSGLiveOld:
		return translator.T("This SGLive gateway is too old for Voxt. Update it.")
	case reasonSGLiveInUse:
		return translator.T("Another client uses SGLive on this desktop. Close it, then try again.")
	case reasonSGLiveModel:
		return translator.T("SGLive could not reach its model. Check that the model server is running.")
	case reasonSGLiveScreen:
		return translator.T("SGLive could not read or use the screen.")
	case reasonSGLiveUnseen:
		return i18n.PlatformFor(translator, "SGLive did not start, because Voxt may not record the screen. Allow Voxt in System Settings → Privacy & Security → Screen & System Audio Recording, then try again. If that does not help, quit and reopen Voxt.", "SGLive could not capture this screen. Check Windows privacy settings and try again.")
	case reasonSGLiveMoved:
		return translator.T("Another app or a system dialog is in front, so SGLive did nothing. Go back to the app where you spoke, then try again.")
	case reasonSGLivePrompt:
		return i18n.PlatformFor(translator, "macOS is asking you something in a system dialog, which only you may answer, so SGLive stopped. Answer it, then try again.", "Windows is waiting for you to respond to a system dialog. Answer it, then try SGLive again.")
	}
	return translator.T("SGLive could not do this request.")
}

// refusal says why a request did not start.
func refusal(e sglive.Event) string {
	if e.Type == "error" {
		return sgliveProblem(i18n.CurrentTranslator(), sgliveReason(e)) + " " + e.Message
	}
	return i18n.T("SGLive did not take this as a request.")
}
